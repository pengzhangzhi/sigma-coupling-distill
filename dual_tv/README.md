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

Results: in progress.
