# DFlash2 on Sigma: sources and differences from the official method

## Sources

| What | Source |
|---|---|
| Architecture + inference | z-lab/dflash @ `07ebd93`, `dflash/model.py` (`DFlash2DraftModel`, `GroupedDynamicCausalConv`, `CandidateSelector`, `dflash_generate`). Vendored verbatim as `official_model.py`; `model.py` instantiates these classes and calls their sub-modules. |
| Architecture hyper-parameters | Released configs `z-lab/Qwen3.8-27B-DFlash2` and `z-lab/Muse-Glimmer-30B-DFlash2` (`config.json`): 5 layers, all `sliding_attention` (window 2048) with `is_causal: false`, `conv_kernel_size 2`, `conv_group_size 16`, `selector_top_k 16`, `selector_rank 256`, draft dims = target dims. |
| **Training recipe** | **Not published by z-lab.** The DFlash2 blog (inco.ai/blog/dflash2), the z-lab README and the model cards contain no loss, lr or schedule, and the official repo has no training code (checked 2026-12-06). vLLM Speculators' docs say the same ("The public DFlash2 implementation specifies inference but does not publish its training objective"). We therefore use **SGLang's SpecForge** (github.com/sgl-project/SpecForge @ `daeb05c5`, cloned to /work/zp70/baseline_src/SpecForge): the `dflash2` objective (`specforge/algorithms/objectives/protocols/dflash2.py`), the selector (`specforge/modeling/draft/heads/candidate_selector.py`), the conv init (`.../layers/conv/grouped_causal.py`), and the hyper-parameters of its **Qwen3.8-27B DFlash2 recipe** (`examples/configs/online/disaggregated/*/qwen3.8-27b-dflash2*.yaml`, the target of the released z-lab drafter). NVIDIA Model-Optimizer PR #3143 calls SpecForge's selector loss "the SGLang/SpecForge DFlash2 reference" and says it is the objective a released DFlash2 drafter (nvidia/Muse-Spark-Open-816B-A42B-DFlash2) was trained with. We could not verify that the z-lab checkpoints were trained this way. |

### The recipe used (SpecForge `dflash2`, Qwen3.8-27B config)

- Loss = `L_unary + alpha * L_sel`, with `alpha = 1.0` (selector coefficient; no selector warm-up or ramp in this recipe; `selector_stop_gradient: false`, so the selector CE also trains the backbone through the unary logits and hidden states).
  - `L_unary = sum_k w_k CE(unary logits_k, x_k) / sum_k w_k`. Here `w_k = exp(-(k-1)/gamma)` with `gamma = 7`, over valid slots k = 1..32 (exponential weighting, the same as DFlash). `x_k` is the data token. The unary logits are Sigma's `ar_head`(normed draft hidden).
  - `L_sel = sum_k w_k [x_k in topK_k] CE_K(scores_k, x_k) / sum_k w_k`. The candidates are the top-16 unary logits. `scores = unary + <A(x_{k-1}) * H h_k, B(c)>`, teacher-forced on the data predecessor `x_{k-1}` (the anchor for k=1). The denominator is shared with `L_unary`. Positions whose data token is outside the top-16 contribute 0 but stay in the denominator (SpecForge; Model-Optimizer PR #3143).
- AdamW, betas (0.9, 0.999) (SpecForge default), weight decay 0. lr 5e-4, linear warm-up over 5% of the steps (3000), then constant (`lr_scheduler: constant`). Grad clip 1.0. No EMA. bf16 autocast with fp32 master weights.
- Init (SpecForge; the official demo has no training init, and its `post_init` leaves the conv base kernels uninitialised):
  - Linear and Embedding weights ~ N(0, 0.02) and RMSNorm = 1 (Qwen3 `_init_weights`).
  - Each dynamic conv starts as the exact identity: base kernel tap0 = 1, other taps 0, kernel projection 0.
  - Selector: predecessor codebook and hidden projection ~ N(0, 0.02); successor codebook = 0, so the selector starts as plain top-16 truncation of DFlash.
  - The backbone is trained from scratch (no DFlash checkpoint exists for Sigma).
- Block construction (SpecForge/DFlash):
  - Each block is [anchor token, 32 x mask] at positions a..a+32.
  - It attends to the target features of positions < a (fc + RMSNorm of the concatenated layer outputs), and to its own 33 slots bidirectionally.
  - Labels are the data tokens at a+1..a+32.
  - Convolutions are block-local.

## Differences from the official method (and why)

1. **Training recipe is reconstructed**, as described above. The reconstruction is SpecForge's DFlash2 reference objective, not z-lab's own, because z-lab's own was never published.
2. **Target / bindings.** The target is Sigma (26 layers, H=3072, V=131072).
   - Sigma's frozen `encoder.embed_tokens` replaces the target input embedding, and Sigma's frozen `ar_head` replaces the target LM head (`compute_logits`, output_multiplier 1, no softcap).
   - Draft dims mirror Sigma: 32 heads, 8 KV heads, head_dim 128, intermediate 9216, rms eps 1e-5. The released drafters mirror their targets in the same way.
   - The draft RoPE is Sigma's own YaRN. Sigma uses factor = max_pos/orig_max = 4096/16384 and attention scale 1 (see `_yarn_inv_freq` in Sigma's code). Expressed as a Qwen3 `rope_scaling`, it matches Sigma's rotary exactly (0.0 max diff). transformers warns about factor < 1; the warning is harmless.
3. **Target layers.** We use the official `build_target_layer_ids(26, 5)` = **[1, 6, 12, 18, 23]** (layer outputs). This is the official rule; the Muse config follows it.
4. **Mask token.** Sigma has no mask token. We use `<SPECIAL_20>` (id 20), an unused reserved token whose embedding is untrained (norm 0.159, like all unused specials). This mirrors the official practice of a reserved target-vocab token embedded with the frozen target embedding.
5. **Block size.** 33 = anchor + **32** drafts (official configs: 8 or 16). This is the protocol's max draft budget. K = 16 and rank = 256 are unchanged.
6. **Batch / anchors / steps.** We use the shared protocol: 8 rows x 16 anchors per step, 60k steps, our on-policy WildChat data.
   - SpecForge's recipe uses 512 anchors per sequence and 32-64 sequences per step, so our batch has about 100-250x fewer blocks per step.
   - lr and schedule are kept as the recipe gives them; nothing was tuned.
   - Anchor positions follow `scd.data.sample_anchors`: the anchor token can be the last prompt token, and slots past the row end are masked. This is the same as every block baseline. SpecForge instead requires the anchor to be a supervised (reply) token. The shared loop does draft from the last prompt token, so it is kept.
7. **Sliding window.** 2048, non-causal, as in the official configs. It never binds here because prompt plus reply is at most 1024+512 tokens. It is implemented anyway, in both the packed training mask and inference.
8. **Inference sampling.**
   - The official `CandidateSelector.select` samples slot by slot with `softmax(scores/T)` + multinomial.
   - We draw from the same distribution with Gumbel-max over the precomputed K x K transition scores (`causal_head.head.sample_chain`; `transitions` is the same score formula). The q returned for d_j is exactly softmax(score_j(. | d_{j-1})) over the 16 candidates and 0 elsewhere. That matches the official `_rejection_sample` with `draft_indices`. The parity gate checks it against the official q (max abs diff 2e-8).
   - The selector scores are computed in fp32, and the backbone and unary logits in bf16 (cast to fp32 for top-k). The official code keeps scores in the model dtype (bf16).
   - T=1, top-p 1 and no top-k on the target. These are the protocol's sampling settings; the official evals use T=1 with top-p 0.95 / top-k 20.
9. **Loops.** The drafter only embeds the anchor and reads features of positions < anchor, so `native = True`. That is the official dflash_generate structure, where the bonus token is the next anchor. It runs in both `shared_loop` (main table) and `native_loop`.
10. **Draft KV cache.** We cache only context keys/values: the official code appends block keys and then crops them away. The parity gate checks this against the official `DynamicCache` path (1e-5 relative, fp32).
11. **Training forward.** It packs 16 blocks per row into one call with an explicit block mask. Parity with the official per-block forward is 2.4e-5 relative max (fp32).

## Gates (2026-12-06/07, A100-80GB)

1. Parity (`check_parity.py`, fp32, no TF32):
   - RoPE vs Sigma: 0.0.
   - Identity-conv init: 0.0. Initial selector pair term: 0.0.
   - Packed training forward vs the official `DFlash2DraftModel.forward`, per block: 2.4e-5 rel.
   - Incremental inference vs the official DynamicCache path (2 rounds): 1.1e-5 rel.
   - Selector q vs the official `select` (T=1): 2.2e-8 abs.
   - Loss vs a literal SpecForge-formula reference (`score_candidates` imported from SpecForge): 7e-8 rel.
2. Short run (`bl-dflash2-short`, the real 60k schedule, 1000 steps, still in warm-up at lr 1.7e-4):
   - Held-out loss 11.81 -> 7.75.
   - Unary CE 11.80 -> 7.16.
   - Top-16 recall 0.004 -> 0.30.
   - Teacher-forced selector acc 0.14 vs unary top-1 acc 0.086 (averages over 32 slots).
   - 0.568 s/step, 28.6 GB peak. Resume from latest.pt verified.
3. Lossless (step-1000), chi2:
   - shared_loop: 46.6 / 42.6 / 33.3.
   - native_loop: 38.9 / 39.3 / 32.9.
   - AR control: 35.1.
4. Smoke bench (prompts 0:5, seed 0, step-1000):

   | Loop | AL | Draft | Round |
   |---|---|---|---|
   | shared | 1.20 | 13.1 ms | 66.4 ms |
   | native | 1.25 | 13.0 ms | 40.1 ms |

   This checkpoint is barely trained.
5. `compute.json`: 720.8M trainable params, 62 TFLOP/step, 1 GPU. The trainable count splits into backbone+fc+conv 652.9M (conv 23.7M) and selector 67.9M; the frozen Sigma embed + ar_head add 805.3M.
