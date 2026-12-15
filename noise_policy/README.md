# EXP-003 v2: a learned one-step noise policy in front of frozen CD5

Can a small network learn to turn fresh Gaussian noise z into better noise z' = z + f(z, c), using only the prefix
context c that is available at inference time, so that frozen CD5 drafts better? EXP-001/002 showed per-block oracle
noise closes ~90% of the CD5 → Sigma MC-AL gap, and that the gain is context-specific information, not noise norm.

**Answer: only a little.** The best policies recover ~9% of the oracle MC-AL gain offline (+0.07 HM) and give
+0.05 real AL (n.s., 12 seeds) and +2% tok/s on H200 (n.s.). Fine-tuning CD5's weights on the same loss with the same
budget beats every policy: +0.17 HM offline (22% of oracle), +0.12 real AL (significant), +3.8% tok/s (significant).

## Setup

- **Context c**: Sigma's final normed hidden state at the last committed token before the block (3072-d). The real loop
  already computes it to get p for draft slot 0, so no extra forward pass is needed.
- **Policies** (output layer zero-initialized, so step 0 is CD5 bit-for-bit):

  | name | f | params |
  |---|---|---|
  | Context MLP | f(c): Linear(3072,512) → SiLU → Linear(512,512) | 1.84M |
  | Context + noise MLP | f(z, c): Linear(3584,512) → SiLU → Linear(512,512) | 2.10M |
  | Noise Transformer | per-slot Linear(16,128) + Linear(3072,128)(c) + pos emb → 1 pre-norm bidirectional layer (d 128, 4 heads, FFN 512) → LN → Linear(128,16) | 0.60M |
  | CD5 AR-TV fine-tune | no policy; CD5's 5 layers + norm trained (baseline) | 582M trained, 0 added |

- **Loss**: position-weighted (γ 7) full-vocab TV between CD5(z') and Sigma's AR head teacher-forced on the offline
  WildChat continuation, backpropagated through frozen CD5 (including the analytic z-prior term of the head).
  No teacher CD, GAN, noise regression or norm penalty.
- **Training**: 20k steps, batch 8 rows × 16 blocks, AdamW (0.9, 0.95), wd 0.01 (fine-tune: wd 0 as in CD training),
  clip 1, 500 warmup then constant, EMA 0.999. lr {1e-4, 3e-4} for policies, {1e-5, 3e-5} for the fine-tune.
  Same rows, anchors and noise for every run (seeded by step). ~1 H200 GPU-hour each (policies 0.99 h, fine-tune 1.13 h).
- **Offline eval**: the EXP-001/002 512 held-out blocks with their z₀ and MC-AL uniforms (paired); CI = paired
  bootstrap over blocks. Oracle gain = EXP-001 B (+0.757 HM).
- **Real loop**: `scripts/eval_speed.py`, bs 1, T = 1, ≤ 512 new tokens, first 100 held-out prompts, 6 seeds, all
  methods interleaved per prompt with the same seeds; run on H200 and again on A100. CIs: paired bootstrap over prompts.

```
sbatch --export=ALL,ARGS="--arch tf --lr 3e-4 --run tf_lr3e-4" noise_policy/train.sbatch      # train_policy.py
python noise_policy/check_policy.py; python noise_policy/status.py; python noise_policy/summarize.py
SCRIPT=noise_policy/diag.py  ARGS="RUN/ckpt-20000.pt RUN/diag-20000.pt"                          # diagnostics
python scripts/eval_speed.py --name X cd5=cd5.pt pol=cd5.pt+RUN/ckpt-20000.pt --seeds 2 --seed0 0   # real loop
python noise_policy/real_summary.py DIR; python noise_policy/bench_latency.py OUT.json; python noise_policy/plot.py
```

## Correctness checks (`check_policy.py`, all pass)

- Zero-init policy returns z bit-for-bit and identical CD5 logits (all 3 archs).
- Gradients: nonzero at the output layer at step 0 and in every tensor after one update. CD5 and Sigma weight hashes
  are unchanged; CD5 has no trainable parameters.
- No future information: replacing every token at or after the anchor leaves c exactly unchanged (max diff 0.0).
- Real loop: the hidden that `spec_sample` gives the policy matches a clean causal pass at the last committed token
  (2.7% relative max diff, bf16 cache vs full pass). The q used in the accept test is exactly CD5(z + f(z, c))
  (max diff 0.0) and differs from CD5(z).
- Training noise (seed 1e6 + step) never coincides with the eval z₀ / z₁ streams.

## Results

Main table. Offline columns are on the 512 held-out blocks, EMA weights at 20k steps, better lr per method.
Real AL and speed are on H200, 6 seeds × 100 prompts.

| Method | Params added | AR TV (w) | MC-AL HM (Δ [95% CI]) | % of oracle | Real AL (Δ vs CD5 [95% CI]) | Policy latency | Draft latency / round | Speedup vs AR |
|---|---|---|---|---|---|---|---|---|
| Original CD5 | 0 | 0.597 | 2.750 | 0 | 3.187 | 0 | 3.76 ms | 1.394× [1.340, 1.452] |
| Context MLP (lr 1e-4) | 1.84M | 0.580 | 2.821 (+0.071 [+0.036, +0.107]) | 9.4% | 3.276 (+0.089 [−0.030, +0.211]) | 0.07 ms | 3.91 ms | 1.429× [1.380, 1.482] |
| Context + noise MLP (lr 3e-4) | 2.10M | 0.580 | 2.816 (+0.066 [+0.032, +0.097]) | 8.7% | 3.274 (+0.088 [−0.025, +0.200]) | 0.09 ms | 3.93 ms | 1.427× [1.378, 1.478] |
| Noise Transformer (lr 3e-4) | 0.60M | 0.585 | 2.779 (+0.029 [+0.001, +0.055]) | 3.8% | 3.286 (+0.099 [−0.008, +0.208]) | 0.35 ms | 4.24 ms | 1.422× [1.373, 1.476] |
| CD5 AR-TV fine-tune (lr 1e-5) | 0 | 0.565 | 2.916 (+0.166 [+0.114, +0.219]) | 22.0% | 3.305 (+0.119 [+0.003, +0.232]) | 0 | 3.75 ms | 1.448× [1.405, 1.497] |
| Oracle optimized noise (EXP-001 B) | 0 | 0.361 | 3.489 on A100 (+0.757) | 100% | N/A | N/A | N/A | N/A |
| Sigma self-spec | — | 0.490 | 3.575 on A100 | — | 4.459 | — | 14.26 ms | 1.473× [1.398, 1.554] |

AR baseline: 70.5 tok/s on H200. Policy latency is the policy forward alone, measured at bs 1 on H200
(`latency_h200.json`). Draft latency is the measured per-round draft time in the real loop, policy included.

Real AL pooled over H200 + A100 (12 seeds; AL is numerics-independent up to sampling noise):

| | Real AL | Δ vs CD5 [95% CI] |
|---|---|---|
| CD5 | 3.176 | — |
| Context MLP | 3.224 | +0.048 [−0.031, +0.129] |
| Context + noise MLP | 3.229 | +0.052 [−0.022, +0.131] |
| Noise Transformer | 3.224 | +0.048 [−0.026, +0.126] |
| CD5 AR-TV fine-tune | 3.294 | +0.118 [+0.035, +0.204] |
| Sigma self-spec | 4.363 | +1.186 |

Throughput relative to CD5 (tok/s ratio, paired):

| | H200 | A100 |
|---|---|---|
| Context MLP | 1.025 [0.987, 1.064] | 0.999 [0.965, 1.037] |
| Context + noise MLP | 1.023 [0.987, 1.062] | 1.002 [0.969, 1.040] |
| Noise Transformer | 1.020 [0.984, 1.057] | 0.989 [0.958, 1.021] |
| CD5 AR-TV fine-tune | 1.038 [1.003, 1.075] | 1.036 [1.002, 1.073] |

On A100 the policies' AL change is ≈ 0 (+0.008 / +0.018 / −0.004) versus ≈ +0.09 on H200. The CIs (±0.11) overlap,
so this is sampling noise around a small effect. The pooled estimate is +0.05.

All 16 checkpoints (`summary_offline.json`): the lr choice barely matters for the MLPs (+0.06–0.07 at 20k). The
Transformer at lr 1e-4 reaches +0.026. The fine-tune at lr 3e-5 overfits the AM: AM falls 0.32 below CD5 by 20k
while HM stays +0.05, and entropy collapses.

![](exp003v2.png)

## Diagnostics (`diag.py`, A100; Δ HM vs α = 0, i.e. CD5)

| | Context MLP | Context + noise MLP | Noise Transformer |
|---|---|---|---|
| α 0.25 / 0.5 / 0.75 | +0.009 / +0.023 / +0.068 | +0.020 / +0.032 / +0.064 | +0.017 / +0.017 / +0.015 |
| α 1.0 | +0.068 [+0.032, +0.101] | +0.070 [+0.035, +0.104] | +0.028 [−0.001, +0.057] |
| α 1.25 / 1.5 | +0.070 / +0.052 | +0.068 / +0.056 | +0.018 / −0.026 |
| shuffled context (α 1) | **−0.100** [−0.151, −0.053] | **−0.122** [−0.175, −0.073] | **−0.056** [−0.096, −0.020] |
| 3 extra noises z (α 1) | +0.087 / +0.068 / +0.077 | +0.073 / +0.078 / +0.089 | +0.035 / +0.042 / +0.029 |
| ‖z'‖ (CD5 22.6) | 75.8 | 85.0 | 43.2 |
| output sensitivity across 4 noises (CD5 0.049) | 0.081 | 0.079 | 0.061 |
| residual spread std_z f / ‖f‖ | 0 (by construction) | 0.07 | 0.16 |
| distinct top-1 tokens per slot over 4 noises | 1.22 | 1.21 | 1.17 |

- **The policies carry context-specific information.** Giving the policy another prompt's context makes CD5 clearly
  worse than no policy (−0.06 to −0.12). The residual is not a universal direction, and the gain is not a norm effect.
- **The gain plateaus at α ≈ 0.75–1.25.** It is not a step-size problem: the policy found what it can and pushing
  further does not help.
- **Stochasticity is preserved.** The gain holds for every fresh noise tried. Draft sensitivity to z rises
  (0.049 → 0.08), so no collapse to a deterministic draft.
- **The noise input is nearly unused.** The context + noise MLP's residual barely depends on z (spread 0.07), and it
  performs like the context-only MLP. The Transformer uses z more (0.16) but learns slower and less.

## Conclusions

1. From the prefix alone, a learned noise policy recovers ~4–9% of the oracle gain offline. Real AL gain is
   +0.05 (n.s. with 12 seeds); real tok/s gain is ≤ 2.5% (n.s.). Policy latency is negligible for the MLPs
   (0.07–0.09 ms, +0.15 ms per draft round) and visible for the Transformer (+0.5 ms per round). No variant reaches
   the 25% milestone.
2. With the same loss, data and budget, updating CD5's weights is roughly 2× as effective (+0.17 HM, +0.12 real AL,
   +3.8% tok/s, all significant). It does so by sharpening (entropy 3.05 → 2.02) rather than by recoupling to noise
   (sensitivity stays 0.045). Noise-side optimization alone is not the more effective knob on a frozen drafter.
3. This replicates the first EXP-003 runs (no EMA, 10k steps, hidden 1024; `../noise_opt/README.md`): same plateau,
   same "context helps, z unused" pattern. The result is robust to architecture, lr, EMA and training length.
4. The oracle's per-block gain is therefore mostly not predictable from c through a ~500k–2M-parameter map. Either
   the useful information is about the specific continuation (not in c), or the map from c to good noise is far
   harder than a small network can fit. The privileged-input diagnostic (give f the gold continuation) would separate
   the two.

Caveats:
- Offline numbers are on H200 (baseline HM 2.750). The oracle and Sigma references are from A100 EXP-001
  (baseline 2.748); compare deltas.
- Real-loop checkpoints are the 20k EMA weights (the final step, not selected on the eval set). The better lr per
  method was chosen on the offline eval.
- Two training jobs (Context + noise MLP lr 3e-4, fine-tune lr 1e-5) were preempted after step 19k and resumed from
  their 19k state. The data order is replayed, but the 19k–20k segment re-ran with a fresh CUDA RNG state; the
  training noise is seeded per step, so it is identical.
