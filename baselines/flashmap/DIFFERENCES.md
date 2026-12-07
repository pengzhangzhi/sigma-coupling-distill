# FlashMap on Sigma: differences from the official code

Official sources (cloned to /work/zp70/baseline_src):

- `flashmap/` (al-jshen/flashmap @ ff1476f): the release inference code (`flashmap/modeling_flashmap.py`). It has no training code.
- `flashmap_specforge/` (al-jshen/SpecForge @ flashmap, 78c0cdd): the training code (`specforge/modeling/draft/flashmap.py`, `specforge/algorithms/flashmap/model.py`) and the recipes (`examples/configs/offline/colocated/qwen3-8b-flashmap-{flow,map}-offline.yaml`).
- `flashmap_speculators/` (al-jshen/speculators @ flashmap, 835619f): a second official training port with the same objective. I used it to cross-check the recipe.

Paper: arXiv 2610.24365.

The port (`model.py`) is the SpecForge model and objective, line for line, with the same parameter names. `parity.py` loads the same weights into the official classes, imported from their repo paths, and checks:

- **Stage 1:** loss and every gradient match exactly (abs diff 0.0).
- **Stage 2:** loss and every gradient match exactly (abs diff 0.0).
- **Release `draft()` vs ours:** logits match to 3.6e-7 for 1-jump and 2-jump drafts from the same noise.
- **Training vs inference:** our training-time (0,1) jump matches our inference draft to 2.4e-7.

To run the official code, `parity.py` stubs only its transformers-5 and sglang imports.

## Adaptation to Sigma

| | Official (Qwen3-8B) | Here | Why |
|---|---|---|---|
| Target layers | 5 decoder-layer outputs `[1,9,17,25,33]` of 36 | `[1,6,12,18,23]` of 26 | Same rule as official (DFlash's `build_target_layer_ids`: start 1, end L-3, evenly spaced). SpecForge's FlashMap default picks layers this way. These are layer outputs (`hidden_states[i+1]`), captured with `FeatureTap`. |
| Embedding / LM head | target `embed_tokens` / `lm_head`, frozen | `model.encoder.embed_tokens` / `model.ar_head` (no bias), frozen, not part of the drafter's weights | |
| V, target H | 151936, 4096 | 131072, 3072 | The decoding-error schedule is recomputed for V=131072, as the official config does from `vocab_size`. The 2-jump grid is [0, 0.81619, 1] (Qwen3: 0.81726). |
| Block size K | 16 | 32 | Protocol: max draft length 32, the same as CD5. Every slot is a draft token, at positions anchor+1 .. anchor+32. |
| DiT | 6 blocks, width 2048, 16 heads, MLP 8192 (GELU), cond 256, QK-norm, adaLN-Zero, interleaved RoPE θ=1e4 | Same | Trainable params: 483,196,416 (teacher). The student adds the end-time embedding: see compute.json. |

## Training protocol

| | Official recipe | Here | Why |
|---|---|---|---|
| Data | 500k PerfectBlend prompts, target-regenerated replies, features cached offline | On-policy Sigma AR samples at T=1 (the shared 50k rows); features computed online by a frozen bf16 Sigma clean pass every step | Protocol. Both use target-generated data, which the official docs require for the flow. |
| Batch | 256 sequences, packed to 4096 tokens; 512 anchors/row for the flow and 128 for the map (about 131k / 33k blocks per step) | 8 rows × 16 anchors = 128 blocks/step, in **both** stages | Protocol. The official map stage uses 1/4 of the flow's anchors **only to save memory** (SpecForge and speculators docs). At 16 anchors/row memory is not binding, so we keep the protocol's 16. |
| Steps | Flow 20 epochs (paper: 39k steps); map 12 epochs (paper: 23k) | Flow **60k**; map **36k** = 60k × 12/20 | Protocol for stage 1. Stage 2 keeps the official config's epoch ratio, 20:12. The paper's 39k:23k (1.70) is the same ratio as 60k:35.4k. |
| LR / schedule, flow | AdamW (0.9, 0.95), peak 6e-4, cosine to 0 with 4% linear warmup, wd 0.1 on matrices only, clip 1.0 | Same | The official docs suggest lowering lr for much smaller batches. The protocol says to keep the official lr, so it is **not** rescaled. Our batch is about 1000× smaller in blocks. |
| LR / schedule, map | 5e-5, WSD (4% warmup, hold, cosine to 0 over the last 20%), no wd, clip 1.0 | Same | |
| Slot weights | exp(-k/7), k = 0 for the first drafted token | Same | With K=32, slots 16-31 get weight < 0.1, as the official formula gives. |
| Time sampling | Flow: τ~U[0,1] per block, t = τ⁻¹(...). Map: exact 50% diagonal (s=t), 1/16 of the rest on (0,1), others h~U, τ_s~U[0,1-h], u at the τ-midpoint, antithetic stratification | Same | Map categories and times are drawn for the global batch of 128 blocks, then sliced per GPU, so a 1-GPU run and a 2-GPU run see the same draws. Officially each rank stratifies its own blocks. |
| Map objective | sg(teacher D_s) on the diagonal; sg(λ δ_{s,u} + (1-λ) δ_{u,t}(X_{s,u})) elsewhere; soft-target CE (= KL gradients); map initialized from the flow with a zero-output end-time embedding | Same (verbatim port) | |
| Anchors | DFlash sampler on packed rows: the anchor and its next token are supervised | `scd.data.sample_anchors` (same as every baseline): the first drafted token lies in the reply. The anchor (= first − 1) can be the last prompt token. Slots past the row end are unsupervised. | Harness. |
| Precision | bf16 parameters with fp32 master copies (SpecForge BF16Optimizer) | fp32 parameters + bf16 autocast; the frozen teacher in bf16; CE / KL in fp32 | The same mixed-precision regime in standard form. **Caveat (fixed before the long distillation run):** under autocast, the stage-2 student's weights are first cast inside the `no_grad` semigroup target, and autocast caches those casts without grad_fn. We call `torch.clear_autocast_cache()` before the graded evaluation; without it, only the context path (fc / anchor) trained. `parity.py` now checks gradient coverage under autocast for both stages. |
| Attention | flex_attention (or the official sdpa backend) | The official sdpa path with a boolean mask | No flex/compile dependency. The math is identical. |
| Loss normalization | Per rank (Σ w·ℓ / Σ w), gradients averaged across ranks | Same | |
| EMA / validation | None / in-loop eal metrics | None / no in-loop eval | The coordinator evaluates. |
| Hardware | 32 H200 | Both stages were trained on 2 H200s (h200-hp), because the A100s were preempted on 2026-12-07. Training hardware does not change the result: the global batch and the seeds are identical. Final timing is done on A100 by the coordinator. | |
| Randomness | Global RNG seeded with seed + rank | Generators seeded per (step, rank); rows and anchors seeded per step as in scripts/train.py | Exact resumability. |

## Inference

- **1-step** (`build`, or a `#steps=1` suffix on the path): one jump δ_{0,1}. Noise is drawn as z @ Lᵀ with z ~ N(0, I_H) and L Lᵀ = EᵀE. This is the release code's trick and has the same distribution as x₀E.
- **2-step** (`build2`, or a `#steps=2` suffix on the path): jumps 0 → 0.81619 → 1 on full-vocabulary noise, as in the release `FlashMapDraftModel.draft`.
- **Paper's "top-16 correction":** the paper's appendix B describes a serving-time approximation for multi-jump drafts, which embeds only the top-16 tokens of each slot's correction. It is **not** used, because the release transformers code does not use it. Our 2-step draft is the exact one. This makes 2-step drafting slower than an optimized server would be. Acceptance is unchanged, per the paper.
- **Proposal q:** q = softmax(final logits) per slot. Slots are sampled independently from q with `gen`; given the noise, q is exact, so the loop stays lossless.
- **Stage-1 teacher as a drafter** (for the gates and ablations only): N Euler steps of the flow on the decoding-error grid, x ← ((1−t)x + (t−s)D_s(x))/(1−s). The default is N=16, the paper's teacher comparison point. Override it with `#steps=N`.
- **native=True:** the drafter uses Sigma's features of committed positions before the anchor plus the anchor's token embedding, as in the official code. It runs in both loops.
- **Context cache:** a preallocated cross-attention K/V cache, as in the release `FlashMapCache`.
- **dtype:** the drafter runs in bf16, the release dtype.
