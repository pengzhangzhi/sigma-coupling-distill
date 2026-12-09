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

## Results

Pending.
