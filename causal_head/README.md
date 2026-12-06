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

Results: in progress.
