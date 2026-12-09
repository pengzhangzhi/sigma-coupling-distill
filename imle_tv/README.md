# IMLE-TV fine-tuning of CD5

Starts from CD5 (`data/cd5_tv_60k.pt`) and trains for 200k more steps with a min-over-K loss against Sigma's AR verifier. Nothing else is added.

For each training block (a context plus 32 on-policy tokens):

1. Draw K=5 noise blocks.
2. Score the student's draft for each one, without gradients:

       L_k = Σ_i w_i TV(q_s(·|z_k)_i, p_AR_i) / Σ_i w_i,   w_i = exp(-i/7)

3. Keep the single argmin noise block, chosen over all 32 slots together.
4. Recompute the student on that noise block with gradients and train on L_{k*}.

Details:

- p_AR is Sigma's AR head at T=1, teacher-forced. It is computed once per step and shared by all 5 candidates.
- Inference is unchanged: one fresh z and one student call.
- Settings: lr 1e-5 (warmup 100, cosine to 10%); batch 8 rows × 16 blocks; EMA 0.999; same data and seeding as `scripts/train.py`. Training ran on 4×A100 DDP at 0.28 s/step.

```bash
python imle_tv/check_imle.py        # efficient step == naive min-over-K (loss exact, grad cos > 0.99999)
torchrun --nproc_per_node 4 imle_tv/train_imle.py --run cd5-imle-k5 --steps 200000
python imle_tv/report.py --run_dir runs/cd5-imle-k5 --res results/imle --out imle_tv/results
```

`train.sbatch` and `eval.sbatch` are the Slurm jobs we ran. Evaluation uses real decoding on A100: 100 held-out prompts × 3 paired seeds, T=1, every 20k additional steps.

## Results: no gain, stopped at 49k of 200k additional steps (2026-12-09)

We stopped early (user decision) after two real-loop checkpoints showed no gain. Compute used: 17.7 A100-hours of training.

| Method | Total steps | Real AL ↑ | Δ drafted/round vs CD5 [95% CI] | Expected AL ↑ | AR TV ↓ | Draft ms | Tok/s ↑ | Speedup ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original CD5 | 60k | 3.203 | — | 4.792 | 0.7828 | 6.3 | 55.6 | 1.41× |
| CD5 + IMLE-TV | 80k | 3.188 | -0.014 [-0.180, +0.160] | 4.627 | 0.7616 | 6.4 | 54.6 | 1.38× |
| CD5 + IMLE-TV | 100k | 3.230 | +0.028 [-0.159, +0.226] | 4.775 | 0.7606 | 6.5 | 54.4 | 1.38× |

A100, 100 held-out prompts × 3 paired seeds, T=1. AR 39.5 tok/s; Sigma self-spec AL 4.230, 1.38×. Real AL includes the bonus token. Expected AL / AR TV: offline, held-out on-policy rows, EMA weights, one fresh z.

Held-out diagnostics (EMA weights, fixed anchors and noise; `runs/cd5-imle-k5/eval.jsonl`):

| Total steps | Expected AL | Weighted AR TV, 1 random z | Weighted AR TV, best of 5 z | Noise sensitivity TV(q(z1), q(z2)) | TV to Sigma draft |
|---|---:|---:|---:|---:|---:|
| 60k (CD5) | 4.79 | 0.606 | 0.601 | 0.05 | 0.57 |
| 80k | 4.63 | 0.600 | 0.540 | 0.27 | 0.72 |
| 100k | 4.78 | 0.599 | 0.538 | 0.28 | 0.72 |

Sigma's own noise sensitivity is 0.19.

**What happened**

- **IMLE optimized the best of 5.** The held-out best-of-5 TV fell 0.601 → 0.538, and on training batches the best-of-5 TV kept falling over the run.
- **A single random z barely improved.** Its weighted TV went 0.606 → 0.599, and inference uses exactly one random z.
- **The student learned to use the noise.** CD5 had nearly collapsed it (sensitivity 0.05). The model now spreads its outputs across z so that one of the 5 draws fits, instead of improving the typical draw.
- **Real AL stayed tied with CD5**, within ±0.2 at 95% confidence.

![curves](results/imle_curves.png)
![diagnostics](results/imle_diagnostics.png)
