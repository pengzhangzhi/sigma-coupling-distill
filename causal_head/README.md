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
