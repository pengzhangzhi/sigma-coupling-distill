# Why adversarial (DMAD-style) fine-tuning does not improve CD5: debugging log, 2026-12-12

All runs: init `cd5_tv_60k`, 10k steps, 2 GPUs, DMAD recipe (G lr 2e-6, D lr 2e-5, AdamW β (0, 0.99), wd 0.01,
clip 10, 500-step warmup, G-then-D) unless noted. Trainer: `train_gan2.py`; status table: `status.py 'r*'`;
figure: `plot_debug.py` → `mcal_debug.png`.

**Metric.** `mcal.py` measures draft-conditioned Monte-Carlo acceptance: sample a draft d ~ q(·|z), have Sigma verify
it teacher-forced on [prefix, d], and compute AL = 1 + Σ_k Π_{i≤k} min(1, p/q). It averages over 2643 held-out blocks.
The harmonic mean over anchors (`mc_al_hm`) is the real-loop proxy, because real rounds land on positions with
density ∝ 1/AL. It ranks the known checkpoints the same way the H200 real loop does:

| ckpt | MC-AL HM (Δ vs CD5, paired 95% CI) | real AL (H200) |
|---|---|---|
| CD5 | 2.644 | 3.266 |
| pure-DMAD 2k | −0.060 [−0.082, −0.037] | 3.099 |
| pure-DMAD 10k | −0.157 [−0.185, −0.128] | — |
| TV+GAN 30k | +0.035 [+0.009, +0.060] | 3.254 (−0.01, n.s.) |
| Sigma | +0.762 | 4.48 |

The noise floor is about ±0.025. The real loop with 3 seeds resolves only about ±0.17, so it can't see effects of
this size; MC-AL can.

## Results (Δ MC-AL HM at the best or last eval; full curves in `mcal_debug.png`)

| family | run | Δ MC-AL HM | other |
|---|---|---|---|
| diffusion critic, noised t<0.5, SN | soft emb | −0.116 @10k | TV .57→.72, entropy ↑ |
| | sampled tokens (ST) | −0.095 @10k | |
| | sampled + gap routing | −0.078 @10k | |
| | sampled, G lr 5e-7 | −0.038 @10k | slower drift, same direction |
| control | **random frozen D** | **collapse (MC-AL 1.01)** | weighted gradient norm 0.001 |
| | AR head only | −0.092 @10k | |
| hybrid TV + diffusion GAN | λ 0.04 (GAN ≈ TV gradient norm) | +0.016 @10k (n.s.) | |
| | λ 0.15 | +0.008 | |
| AR-path critic (Sigma AR stack, 3072-d emb, causal) | sampled, pure GAN | collapse (1.03) | D accuracy → 1.00 |
| | soft, pure GAN | −0.033 @2k (stopped) | |
| | TV + GAN λ 0.04 | −0.004 @10k | |
| | TV + GAN λ 0.15 | −0.032 @5k (stopped) | cos(TV, GAN) → −0.46 |
| **oracle critic** (exact verifier acceptance, REINFORCE) | oracle only | **+0.060 @5k** | TV .57→.59 |
| | TV + oracle 0.1 | +0.032 @9k | |
| | TV + oracle 0.1, lr 1e-5 | +0.037 @3k | |

## Findings

1. **The adversarial generator gradient is mostly noise, and Adam amplifies it.** The cosine between GAN gradients
   from the two GPUs' batches is 0.00–0.04 for every learned critic (TV: 0.05–0.5). With β₁ = 0, Adam takes a full
   lr-sized step regardless of gradient size. A *random frozen* critic, whose weighted gradient norm is 0.001,
   still collapses CD5 within 2k steps. So λ does nothing in pure-GAN mode, and pure DMAD is a random walk away from
   CD5 whose speed is set by lr. The ordering by lr (5e-7 drifts slowest) confirms this.
2. **The critic is not the bottleneck; it learns real signal.** `d_probe.py` on the noised, sampled-token critic:
   - Gold blocks are called real 81–85% of the time; the *same* tokens shuffled within the block only 2–18%.
   - Student samples and student argmax score identically, so the critic isn't reading entropy or sharpness.
   - Teacher samples sit between gold and student.
   The critic detects block coherence. What fails is turning its verdict into a per-token update.
3. **The diffusion-path critic sees tokens through a 16-d embedding.** Its gradient per slot is a direction in 16-d
   space, which spreads mass onto every token whose embedding aligns with it. Student entropy rises in every
   diffusion-critic run (3.1 → 3.5–4.3) and teacher TV gets worse. Moving the critic to the AR path (3072-d
   embeddings) fixes that symptom (entropy flat), but the critic then wins outright, and pure GAN collapses anyway.
4. **Ceiling: even a perfect critic barely helps.** The oracle replaces D with the exact quantity an optimal critic
   approximates, the verifier's acceptance of the student's own sampled block. It is the only family that moves
   MC-AL up, and only by +0.03 to +0.06 (about 1–2%), plateauing by about 5k steps. A learned GAN critic is a noisy
   approximation of this signal, so the most adversarial fine-tuning of this 5-layer one-step drafter could buy is
   about +0.05 MC-AL. That is roughly 7% of the CD5→Sigma gap (+0.76), which looks like a capacity/coupling limit
   (see depth scaling: 10L/15L reach 3.84/4.07 real AL), not something the training objective can reach.
5. **Real-loop check** (H200, 100 prompts × 6 seeds, all three interleaved per prompt, paired bootstrap over prompts;
   `evr.sbatch`, `results/dmad/h200/speed_oracle_paired*`):

   | drafter | tokens/round | Δ vs CD5 [95% CI] | tok/s |
   |---|---|---|---|
   | CD5 | 3.187 | — | 94.0 |
   | oracle only, 5k | 3.277 | **+0.090 [−0.026, +0.209]** | 96.7 |
   | TV + oracle 0.1, 10k | 3.212 | +0.025 [−0.085, +0.133] | 94.8 |

   The direction matches MC-AL (+0.060 / +0.032). It is not significant, and it is the *upper bound* for any critic.

## Verdict
DMAD fails here for structural reasons, not hyperparameter ones:
- The adversarial gradient is unbiased-but-noisy, and Adam turns noise into drift.
- The 16-d diffusion input space smears the critic's token-level verdict across the vocabulary.
- Even the exact signal the critic should learn yields at most about 2% MC-AL.

Not worth pursuing further for CD5. If anything, use a direct verifier-acceptance RL term (the oracle) as a small
add-on, but its upside is ≤ about +0.05 AL.
