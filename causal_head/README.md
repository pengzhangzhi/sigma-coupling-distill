# Causal candidate head (DFlash2-style) on the coupling-distilled drafter

Experiment: keep the 5-layer coupling-distilled drafter frozen and add DFlash2's causal `CandidateSelector`:
take the top-K (16) backbone draft logits per slot, rescore each candidate with
`unary + <pred_emb(previous token) * W h_slot, succ_emb(candidate)>` (rank 256, ~68M params for Sigma's 131k vocab),
and sample the 32 slots left to right. The Gaussian noise z and the one-call parallel backbone are unchanged.

- **Training:** teacher-forced CE over the K candidates on Sigma's own T=1 samples (the same on-policy data, anchors and exp(-k/7) slot decay as the backbone). Slots whose target is not in the top-K are masked.
- **Inference:** all K×K transition scores of a block in one einsum, then a Gumbel-max chain. The loop accepts with the exact conditional q_j(·|d_{j-1}), renormalized over the candidates, so T=1 speculative sampling stays lossless.

```bash
python causal_head/check_head.py      # vs DFlash2's sequential select, loop == scripts/eval_speed loop, losslessness
python causal_head/train_head.py --run cd5-causalhead --steps 40000 --keep_every 5000
python causal_head/eval_head.py --name final --seeds 3 cd5=data/cd5_tv_60k.pt \
    --head cd5_head=data/cd5_tv_60k.pt::runs/cd5-causalhead/head-40000.pt
```

## Results (WildChat writing, 100 held-out prompts x 3 paired seeds, T=1, 1xH200, all methods interleaved on one GPU)

| Method | Tokens / round [95% CI] | Draft latency | Head latency | Tok/s | Speedup vs AR [95% CI] |
|---|---:|---:|---:|---:|---:|
| Sigma self-spec | 4.48 [4.21, 4.79] | 14.4 ms | — | 103.6 | 1.47x [1.39, 1.58] |
| Ours (TV only, 5L) | 3.27 [3.11, 3.44] | 3.7 ms | — | 100.3 | 1.43x [1.36, 1.51] |
| Ours + causal head (40k steps) | 3.14 [2.99, 3.29] | 4.1 ms | 0.49 ms | 94.6 | 1.35x [1.29, 1.41] |

AR 70.2 tok/s. Paired: head − no head = −0.13 [−0.31, +0.04] tokens/round, −0.081 [−0.156, −0.007] speedup.

**The head does not help.** It learns offline (held-out candidate CE 2.50 → 1.32, top-1 19.5% → 28.1%, teacher-forced
expected AL 4.80 → 4.82) but real AL is flat from step 0 (`results/curve.json`). The cost is the top-K restriction itself
(`diag_trunc.py`, seed 0: full softmax 3.373, top-64 3.337, top-16 3.089): the coupled drafter's q(.|z) is sharp and
z-specific, so Sigma's sampled token is in its top-16 only 42.7% of the time, and the dropped tail is exactly
what sometimes gets accepted. A first-order predecessor correction cannot recover it.

## Shortlist size K (inference only; frozen backbone, K=16-trained head applied zero-shot at larger K)

`eval_k.py`. 100 prompts × 3 paired seeds, T=1, **8×A100** (the H200s were busy), so every method, AR included, was re-benchmarked
together. Absolute speedups are not comparable to the H200 tables above. Head ON at K≠16 is out of training distribution.

| Method | K | Causal head | Real AL [95% CI] | Draft latency | Head / selection | Tok/s | Speedup [95% CI] |
|---|---:|---|---:|---:|---:|---:|---:|
| Original CD5 | full | OFF | 3.20 [3.07, 3.35] | 6.40 ms | — | 55.0 | 1.40x [1.34, 1.47] |
| CD5 | 16 | OFF | 2.93 [2.77, 3.09] | 6.51 ms | 0.32 ms | 50.0 | 1.28x [1.21, 1.35] |
| CD5 | 16 | ON | 3.06 [2.91, 3.22] | 6.79 ms | 0.60 ms | 51.7 | 1.32x [1.26, 1.39] |
| CD5 | 256 | OFF | 3.08 [2.94, 3.24] | 6.54 ms | 0.34 ms | 52.6 | 1.34x [1.28, 1.41] |
| CD5 | 256 | ON | 3.08 [2.94, 3.24] | 6.96 ms | 0.76 ms | 51.8 | 1.32x [1.26, 1.39] |
| CD5 | 1024 | OFF | 3.09 [2.95, 3.25] | 6.54 ms | 0.35 ms | 52.7 | 1.35x [1.28, 1.42] |
| CD5 | 1024 | ON | 3.10 [2.98, 3.23] | 8.46 ms | 2.27 ms | 50.8 | 1.30x [1.25, 1.35] |

AR: 39.2 tok/s. Paired differences:
- Head ON − OFF: K=16 +0.13 [−0.07, +0.33] AL; K=256 −0.00 [−0.19, +0.17]; K=1024 +0.01 [−0.17, +0.18]. Speedup at K=1024: −0.05 [−0.12, +0.03].
- vs full vocabulary: K=256 OFF −0.12 [−0.29, +0.04] AL; K=1024 OFF −0.11 [−0.26, +0.03]; K=1024 ON speedup −0.11 [−0.18, −0.03].

Offline coverage of Sigma's own T=1 samples (`results/offline_coverage.json`):

| K | Sigma-sampled token in top-K | Drafter q-mass kept |
|---:|---:|---:|
| 16 | 0.43 | 0.74 |
| 64 | 0.55 | 0.83 |
| 256 | 0.67 | 0.90 |
| 1024 | 0.78 | 0.94 |

Lossless χ² (first two tokens vs AR): 43.5 for K=1024 ON and 39.7 for K=256 OFF (df 40). "full" reproduces `scd.spec.spec_sample` token for token.
**No configuration beats the full-vocabulary drafter.** The head adds nothing at K≥256 and costs latency.
