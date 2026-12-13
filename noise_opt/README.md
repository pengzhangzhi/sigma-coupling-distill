# EXP-001: oracle noise optimization of frozen CD5

Only the student's input noise z (32 slots × 16 = 512 dims per block) is optimized: Adam, 100 steps, no regularization.
Student `cd5_tv_60k`, Sigma (teacher and AR verifier) and every weight stay frozen; the weight hashes are checked
before and after. The run uses 512 held-out WildChat blocks drawn from the `dmad_tv/mcal.py` pool (same anchors and
same z₀ stream). Loss: position-weighted full-vocabulary TV (γ = 7) against a fixed target:
- **A:** the Sigma diffusion draft at the original z₀.
- **B:** the AR head teacher-forced on the on-policy continuation.

MC-AL uses K = 8 drafts per block, sampled from the *optimized* student, with uniforms fixed per block/draw/slot so
every step and variant is paired. Each draft is verified by Sigma's AR head on [prefix, draft], with
a = min(1, p/q_student). The CI is a paired bootstrap over blocks for the change in harmonic mean vs step 0.

    sbatch --export=ALL,TGT=teacher,LR=0.1 noise_opt/run.sbatch    # noise_opt.py; then plot.py, decompose.py

**Checks:**
- Weights are unchanged.
- Noise gradients are nonzero and finite.
- Targets are unchanged.
- Step-0 MC-AL is 4.966 (K = 8) vs 4.979 from mcal.py's 1-draw dump on the same blocks (−0.013 ± 0.045).

## Results (512 blocks; weighted TV unless noted; displacement = mean ‖z − z₀‖ / ‖z₀‖)

**A: teacher target, lr 0.1**

| step | teacher TV | AR TV | top-1 vs teacher | expected AL | MC-AL AM | MC-AL HM (Δ, 95% CI) | entropy | ‖z‖ | displacement |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.445 | 0.598 | 0.379 | 4.894 | 4.966 | 2.748 | 3.05 | 22.6 | 0 |
| 1 | 0.439 | 0.594 | 0.386 | 4.976 | 5.040 | 2.764 (+0.016 [−0.003, +0.034]) | 3.05 | 22.7 | 0.10 |
| 5 | 0.417 | 0.586 | 0.407 | 5.143 | 5.233 | 2.799 (+0.051 [+0.028, +0.076]) | 3.05 | 24.6 | 0.44 |
| 10 | 0.396 | 0.578 | 0.428 | 5.268 | 5.366 | 2.838 (+0.090 [+0.062, +0.123]) | 3.04 | 28.5 | 0.79 |
| 20 | 0.359 | 0.566 | 0.470 | 5.450 | 5.552 | 2.922 (+0.174 [+0.134, +0.217]) | 3.03 | 37.5 | 1.32 |
| 50 | 0.276 | 0.546 | 0.563 | 5.805 | 5.970 | 3.071 (+0.323 [+0.255, +0.396]) | 2.98 | 56.1 | 2.24 |
| 100 | 0.216 | 0.534 | 0.648 | 6.039 | 6.268 | 3.192 (+0.444 [+0.365, +0.531]) | 2.89 | 68.9 | 2.86 |

**A: teacher target, lr 0.01**

| step | teacher TV | AR TV | expected AL | MC-AL HM (Δ) | displacement |
|---|---|---|---|---|---|
| 10 | 0.439 | 0.594 | 4.976 | 2.755 (+0.007 [−0.009, +0.024]) | 0.10 |
| 20 | 0.432 | 0.592 | 5.040 | 2.778 (+0.030 [+0.009, +0.051]) | 0.19 |
| 50 | 0.415 | 0.585 | 5.157 | 2.808 (+0.060 [+0.034, +0.087]) | 0.43 |
| 100 | 0.386 | 0.574 | 5.340 | 2.856 (+0.108 [+0.077, +0.142]) | 0.77 |

**B: AR target, lr 0.1**

| step | teacher TV | AR TV | top-1 vs teacher | expected AL | MC-AL AM | MC-AL HM (Δ, 95% CI) | entropy | ‖z‖ | displacement |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.445 | 0.598 | 0.379 | 4.894 | 4.966 | 2.748 | 3.05 | 22.6 | 0 |
| 1 | 0.442 | 0.592 | 0.383 | 4.985 | 5.043 | 2.757 (+0.009 [−0.009, +0.025]) | 3.05 | 22.7 | 0.10 |
| 5 | 0.433 | 0.575 | 0.390 | 5.179 | 5.244 | 2.822 (+0.074 [+0.049, +0.100]) | 3.06 | 24.6 | 0.44 |
| 10 | 0.428 | 0.558 | 0.396 | 5.348 | 5.407 | 2.888 (+0.141 [+0.111, +0.173]) | 3.06 | 28.7 | 0.81 |
| 20 | 0.422 | 0.524 | 0.402 | 5.608 | 5.582 | 2.995 (+0.247 [+0.202, +0.291]) | 3.07 | 38.6 | 1.39 |
| 50 | 0.434 | 0.440 | 0.375 | 6.216 | 6.065 | 3.256 (+0.508 [+0.432, +0.585]) | 3.06 | 62.4 | 2.54 |
| 100 | 0.454 | 0.361 | 0.348 | 6.821 | 6.500 | **3.489 (+0.741 [+0.640, +0.842])** | 2.92 | 80.1 | 3.37 |

**B: AR target, lr 0.01**

| step | teacher TV | AR TV | expected AL | MC-AL HM (Δ) | displacement |
|---|---|---|---|---|---|
| 10 | 0.442 | 0.592 | 4.986 | 2.757 (+0.009 [−0.009, +0.026]) | 0.10 |
| 20 | 0.439 | 0.587 | 5.053 | 2.786 (+0.038 [+0.020, +0.057]) | 0.19 |
| 50 | 0.432 | 0.573 | 5.202 | 2.826 (+0.078 [+0.051, +0.106]) | 0.44 |
| 100 | 0.424 | 0.548 | 5.436 | 2.917 (+0.169 [+0.132, +0.205]) | 0.81 |

**Reference: Sigma teacher at z₀**

| teacher TV | AR TV | expected AL | MC-AL AM | MC-AL HM (Δ vs CD5) | entropy |
|---|---|---|---|---|---|
| 0 | 0.490 | 9.186 | 9.582 | 3.575 (+0.827 [+0.701, +0.966]) | 2.47 |

**Where the gain comes from** (`decompose.py`). Split the logits into the backbone part, head(student(z)), and the
analytic prior, (α/σ²)·z·Eᵀ, and move only one of them to the optimized z. The backbone accounts for 91–94% of the
TV reduction in all four runs and the prior term for 7–10%. So the gain is not the optimizer writing tokens
directly through the linear prior; the frozen 5-layer student does it.

![](noise_opt.png)

## Answers to the research questions
- **Teacher TV without touching weights:** 0.445 → 0.216 weighted (−51%), with top-1 agreement 0.38 → 0.65 (A, lr 0.1).
- **Approach or beat Sigma?** AR-guided noise reaches MC-AL HM 3.489 vs Sigma 3.575. That closes 90% of the CD5→Sigma
  gap, and AR TV (0.361) ends up *below* Sigma's (0.490). It does not beat Sigma on MC-AL. Expected AL 6.8 vs 9.2 and
  arithmetic-mean MC-AL 6.5 vs 9.6 show Sigma still has much longer best-case runs.
- **Does teacher-TV improvement give MC-AL?** On average yes: A gives +0.44 HM. Per block, though, TV reduction and
  MC-AL gain barely correlate (r between −0.03 and +0.25).
- **AR target vs teacher target:** the AR target is more effective (+0.74 vs +0.44 at lr 0.1; +0.17 vs +0.11 at
  lr 0.01). It does so while teacher TV gets *worse*, so matching the teacher is not the route to acceptance.
- **How far does z move?** Far. The gains are roughly linear in displacement:
  - about +0.03–0.04 at relative displacement 0.19;
  - +0.06–0.08 at 0.44;
  - +0.09–0.17 at 0.8.
  The large gains need ‖z‖ to grow from 22.6 (√512, the Gaussian shell) to 69–80, about 3× the typical norm and far
  outside the Gaussian's typical set. Near the prior, the latent buys little.
- **Consistent or concentrated?** Broad but skewed. Median per-block gain is +0.60 (B, lr 0.1) and +0.33 (A, lr 0.1);
  a long right tail gains 5–15 tokens; few blocks lose.

## Caveats
This is an oracle. B uses the gold continuation's AR conditionals, and z has 512 free dims per 32-token block, enough
to encode the answer. A uses the Sigma teacher's output at z₀, which is available at deployment but costs a 26-layer
call. No inference speedup is claimed. The open question for a learned coupling is whether such z can be
*predicted* from the context alone, and whether they can stay closer to the Gaussian shell.

**Metric note.** "MC-AL HM" is the harmonic mean of per-block MC-AL over blocks; "AM" is the arithmetic mean of the
same numbers. In EXP-001 the step-0 HM is 2.748 and the AM is 4.966. HM is the real-loop proxy: it ranks checkpoints
the same way the real loop does but isn't calibrated (CD5 on the full held-out pool: HM 2.64, real 3.27 tokens/round).

# EXP-002: what is in the optimized noise? (`exp002.py`, `plot002.py`)

Frozen CD5 is evaluated on the same 512 blocks with the same MC-AL uniforms, so every number is paired against z0.
- Norms are over the whole 512-d block vector.
- z* is the EXP-001 lr-0.1 optimum.
- The mean displacement comes from a **separate training split**: `noise_opt.py --held onpolicy_train_25k.pt
  --first_rows 400`, 512 blocks. It reproduces EXP-001 there: B +0.731, A +0.429 HM, with Sigma at +0.949.
- In this run z0 scores HM 2.732 vs 2.748 in EXP-001, because EXP-001 rounded z0 to fp32 before the forward pass
  (bf16 numerics). Paired deltas below use this run's z0.

| condition | B: ‖z‖ | B: ΔHM [95% CI] | A: ‖z‖ | A: ΔHM [95% CI] |
|---|---|---|---|---|
| z0 (CD5) | 22.6 | 0 (HM 2.732) | 22.6 | 0 |
| scale 0 / 0.5 / 1.5 / 2 | — | −0.021 / −0.001 / +0.007 / +0.003 (all n.s.) | — | same |
| scale 3 / 4 | 68 / 91 | −0.066 / −0.250 | | same |
| random Gaussian at ‖z*‖ | 80.1 | −0.132 [−0.181, −0.088] | 68.9 | −0.088 [−0.130, −0.050] |
| z0 + random step of size ‖z* − z0‖ | 79.7 | −0.127 [−0.174, −0.081] | 68.7 | −0.075 [−0.113, −0.039] |
| **z* rescaled to ‖z0‖** | 22.6 | **+0.112 [+0.083, +0.142]** | 22.6 | **+0.092 [+0.066, +0.120]** |
| z* of another context | 80.1 | −0.242 [−0.311, −0.180] | 68.9 | −0.112 [−0.159, −0.071] |
| z0 + another context's displacement | 79.8 | −0.212 [−0.275, −0.157] | 68.8 | −0.114 [−0.167, −0.069] |
| z0 + mean training displacement | 25.0 | +0.012 [−0.005, +0.031] | 24.2 | +0.019 [+0.000, +0.039] |
| interp α = 0.25 / norm-only | 30.1 | +0.125 / +0.009 | 28.1 | +0.086 / +0.009 |
| interp α = 0.5 / norm-only | 45.0 | +0.275 / +0.004 | 39.9 | +0.223 / +0.014 |
| interp α = 0.75 / norm-only | 62.1 | +0.556 / −0.026 | 53.9 | +0.403 / −0.001 |
| interp α = 1 (z*) / norm-only | 80.1 | +0.757 / −0.134 | 68.9 | +0.460 / −0.062 |
| interp α = 1.25 / norm-only | 98.5 | +0.363 / −0.321 | 84.2 | +0.247 / −0.206 |

![](exp002.png)

**Conclusions**
- **Hypothesis A (magnitude) is rejected.** Scaling z0 by 0.5–2× does nothing. Every larger-norm input without the
  learned direction hurts: s·z0 for s ≥ 3, random noise at ‖z*‖, a random step of the oracle's size, and z0
  rescaled to each interpolant's norm.
- **Hypothesis B (information) is supported, and the information is context-specific.**
  - Another context's z* or displacement is *worse* than random noise of the same norm (B: −0.24 / −0.21 vs −0.13),
    so the displacement carries content that actively misleads elsewhere.
  - The mean displacement estimated on the training split, the "universal direction", is worth only +0.01–0.02.
- **Direction and magnitude are both needed.**
  - At the Gaussian norm, the optimized direction keeps +0.11 (B) / +0.09 (A), about 15–20% of the oracle gain.
  - Along the line from z0 to z*, the gain grows faster than linearly (+0.13, +0.28, +0.56, +0.76 at α = 0.25 … 1)
    and overshoots at 1.25.
  - The large norm works as an *amplifier of the informative direction*, not as a benefit in its own right.
- **Implication for the next step.** Of the paths you listed, a context-conditioned noise network (Idea B) fits:
  there is no universal transformation and no magnitude trick to exploit. A prior-preserving version can only reach
  about +0.1 HM (about 13% of the gap). Recovering more requires producing off-shell, context-specific
  displacements, which the student would have to infer from the prefix alone.

**Correction to EXP-002's last bullet.** "z* rescaled to the Gaussian norm" is one projected point, not the best
solution under a Gaussian constraint. So +0.1 is a lower bound for prior-preserving coupling, not a cap.

# EXP-003: learned context-conditioned noise generator in front of frozen CD5 (`train_noise.py`, `status3.py`)

**Setup**
- Model: z' = z + f_φ(·).
  - f_φ is a 2-layer MLP (hidden 1024, SiLU) with a zero-initialized output, so step 0 is exactly CD5.
  - The context h_c is Sigma's final hidden state at the position before the block, after a LayerNorm.
- Training: only φ trains, on the on-policy training rows (8 rows × 16 blocks per step, fresh Gaussian z), with
  AdamW, 200-step warmup, then constant lr, for 10k steps.
- Eval: the EXP-001/002 held-out 512 blocks with z = z0 (unseen contexts, noise never trained on), same MC-AL
  uniforms. Sensitivity is the mean per-slot TV between outputs for two independent noises on the same context.
- **Baselines depend on the GPU type** (bf16 numerics): step-0 HM is 2.750 on H200 (A, B, C) and 2.732 on A100
  (C lr 1e-3, D). Compare deltas within a row.
- The two A100 runs were preempted once and restarted from scratch; the table uses the completed pass.

| variant | f input | loss | GPU | HM step 0 → best (step) → 10k | Δ at best / at 10k | AR TV_w 0 → 10k | teacher TV_w | sensitivity | ‖z'‖ |
|---|---|---|---|---|---|---|---|---|---|
| A | z | AR-TV | H200 | 2.750 → 2.754 (1k) → 2.749 | +0.004 / −0.001 | 0.597 → 0.596 | 0.447 | 0.057 | 30 |
| B | h_c | AR-TV | H200 | 2.750 → 2.813 (4k) → 2.794 | +0.063 / +0.044 | 0.597 → 0.582 | 0.497 | 0.078 | 75 |
| C | z, h_c | AR-TV | H200 | 2.750 → 2.808 (5k) → 2.786 | +0.058 / +0.036 | 0.597 → 0.582 | 0.495 | 0.083 | 71 |
| C, lr 1e-3 | z, h_c | AR-TV | A100 | 2.732 → 2.802 (9k) → 2.793 | +0.070 / +0.061 | 0.598 → 0.582 | 0.495 | 0.085 | 75 |
| D | z, h_c | teacher CD | A100 | 2.732 → 2.750 (6k) → 2.739 | +0.018 / +0.007 | 0.598 → 0.597 | 0.445 → 0.445 | 0.051 | 25 |

Reference, oracle per-block z* (EXP-002): +0.757 HM, AR TV_w 0.361.

**Findings**
- **The amortized generator recovers about 5–9% of the oracle gain** (+0.04–0.07 HM). That is below the 25%
  milestone, and it plateaus by 2–5k steps.
  - The training loss tracks the held-out loss (AR TV_w about 0.583 on both), so this is not overfitting. The
    network finds nothing more from the prefix.
- **Context is what helps; the input noise is unused.** A, the unconditional transform, does nothing, and B (h_c
  only) equals C (z and h_c). What is learned is one context-dependent shift of z. Like the oracle, it pushes ‖z'‖
  to about 70–75.
  - Sensitivity rises from 0.049 to 0.08, so there's no collapse of randomness. If anything, the outputs depend
    more on z.
- **Teacher CD through the noise (D) learns essentially nothing.** Teacher TV stays at 0.445. Per-block
  optimization in EXP-001 cut it to 0.216, but those z* do not generalize into a map from (z, h_c).
- **Interpretation.** The oracle's gain comes from information about the specific continuation (EXP-002), and the
  part of it predictable from the prefix through this channel is small.

**Not yet done**
- Real AL and end-to-end speedup. A +0.06 MC-AL HM change is below the real loop's resolution (about ±0.1 with
  6 seeds), so I held off.
- A diagnostic to separate information from optimization: give f_φ the gold continuation as an extra input (a
  privileged, amortized oracle). If even that stays near +0.06, the gap is amortization or optimization difficulty
  rather than missing information.
