# Sigma teacher: 1 vs 2 diffusion calls per round

This uses the official two-call procedure (`generate_speculative(diffusion_calls_per_round=2)`): a log-SNR grid, a fresh-x0 transition
between calls, and readout from the second call. Drafts are sampled at T=1 with full vocabulary and verified with the standard lossless loop.
`--check`: our greedy loop reproduces the official `generate_speculative` token for token for 1 and 2 calls. The 1-call logits are bit-identical to our
teacher's. T=1 lossless χ² for 2 calls is 35.7 (AR control 36.3, df 40).

100 held-out WildChat prompts × 3 paired seeds, block 32, A100:

| Teacher | Diffusion calls | Real AL (incl. bonus) [95% CI] | Relative AL improvement [95% CI] |
|---|---:|---:|---:|
| Sigma distill-spec-3B | 1 | 4.23 [3.97, 4.54] | baseline |
| Sigma distill-spec-3B | 2 | 4.07 [3.80, 4.36] | −3.9% [−11.0%, +4.0%] |

The second call doubles draft latency (26.4 → 52.1 ms on A100) and does not raise AL.
