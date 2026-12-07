# Dual-teacher coupling distillation (diffusion TV + AR-verifier TV)

Same student, data, init, batch, anchors, optimizer, schedule, slot decay and seed as `scripts/train.py`; only the loss changes:

    L = TV(q_s(.|z, prefix), q_diffusion(.|z, prefix)) + lambda_AR * TV(q_s(.|z, prefix), p_AR(.|prefix, x_<i))

p_AR at each drafted slot comes from Sigma's AR head, teacher-forced on the same on-policy continuation. It is computed online from the
clean pass the diffusion teacher already needs, so step time is unchanged (0.30 s on 1 H200) and nothing is cached. It uses T=1, exactly
as the verifier computes it. Slots past the end of a row are masked from the AR term only. Every 50 steps the two gradients are
computed separately (norms, cosine -> `runs/<run>/grad_decomp.jsonl`), with the same update.

```bash
python dual_tv/check_dual.py --ar                       # AR target == incremental AR pass; no leakage of current/future tokens
torchrun --nproc_per_node 2 dual_tv/train_dual.py --run cd5-dual-l1 --lambda_ar 1 --steps 60000
python dual_tv/check_dual.py --lossless runs/cd5-dual-l1/step-60000.pt
python scripts/eval_speed.py --name dual --seeds 3 cd5_tv=data/cd5_tv_60k.pt dual=runs/cd5-dual-l1/step-60000.pt
```

`--lambda_ar 0` reproduces `scripts/train.py` (step-10/20/30 losses equal to ~1e-4, the run-to-run bf16 noise).

## Results (60k steps, fresh init, H200, 100 prompts x 3 paired seeds, T=1)

| Drafter | Real AL (incl. bonus) | Drafted/round [95% CI] | Draft ms | Speedup |
|---|---:|---:|---:|---:|
| Sigma self-spec | 4.48 | 3.49 [3.22, 3.80] | 14.8 | 1.48x |
| cd5 TV-only | 3.27 | 2.27 [2.12, 2.45] | 3.8 | 1.43x |
| cd5 dual (lambda_AR=1) | 3.29 | 2.30 [2.16, 2.47] | 3.8 | 1.44x |

dual - TV-only = +0.03 [-0.15, +0.21] drafted/round: no measurable effect. Lossless (first-token chi2 28.3, AR control 34.5).
Gradient cosine between the two terms falls 0.75 -> 0.62 over training; the 1-seed curve led by ~0.15 AL until 40k, then converged.
Files: `results/` (speed_final3_summary.json, offline.json, curve).
