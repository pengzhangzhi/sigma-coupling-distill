# DSpark / DFlash on Sigma: differences from the official DeepSpec code

Official source: DeepSpec at upstream commit 005e03b (`/work/zp70/DeepSpec`, not modified):
`deepspec/modeling/dspark/{qwen3/modeling.py,qwen3/config.py,common.py,markov_head.py,loss.py}`,
`deepspec/trainer/{base_trainer.py,dspark_trainer.py}`, `deepspec/utils/optim.py`,
`deepspec/eval/dspark/{evaluator.py,draft_ops.py}`, `deepspec/eval/base_evaluator.py`, `config/{dspark,dflash}/*_qwen3_4b.py`.

One port, two variants, chosen by `cfg["variant"]` in the checkpoint (`drafter.build` handles both):
- **DSpark** = `config/dspark/dspark_qwen3_4b.py`: Markov head (vanilla, rank 256), confidence head on
  [h ; W1[x_prev]] (alpha 1.0), loss 0.1·CE + 0.9·L1 + 1.0·BCE(confidence), decay gamma 4.
- **DFlash** = `config/dflash/dflash_qwen3_4b.py`: the same model with markov_rank 0, no confidence head, CE only,
  decay gamma 4.

## Files
| file | what |
|---|---|
| `model.py` | vendored draft model + loss + LR schedule (torch only, runs in both envs) |
| `sigma_draft.py` | Sigma config / frozen embed, head and RoPE / checkpoint I/O |
| `drafter.py` | `build(model, ckpt)` for the shared loops (DeepSpec eval procedure) |
| `train.py` | online-target trainer (1 GPU, resumable) |
| `parity.py` | gate 1, against the original DeepSpec modules (DeepSpec env) |
| `compute.py` / `compute.json` | gate 5 |
| `gates_misc.sh` | parity + compute + a resume check in one job |

## Kept exactly as the official code
- Draft architecture: 5 Qwen3 decoder layers (q/k per-head RMSNorm, RoPE, GQA, SwiGLU) whose K/V are
  [projected target context ; draft block]. Context = `hidden_norm(fc(concat of 5 target-layer outputs))`, shared by
  all draft layers. Final RMSNorm. Width and head layout are the target's (deepcopy of the target config): H 3072,
  32 q heads / 8 kv heads, head_dim 128, MLP 9216, eps 1e-5. Layers are **not** copies of Sigma layers; the official
  recipe initialises them from scratch.
- Init: `post_init()`: every Linear / Embedding N(0, 0.02), biases 0, norms 1 (checked against the official model in
  the DeepSpec env). Embedding and LM head come from the target and are frozen.
- Block layout and attention: slot 0 = clean anchor token embedding at the anchor position, slots 1..B-1 = mask token;
  slot k predicts anchor+1+k; a block sees the target context strictly before its anchor plus its whole block
  (bidirectional). `eval_mask` = contiguous valid prefix inside the reply.
- Markov head: logits_k + W2 W1[x_{k-1}] (x_{-1} = anchor); teacher-forced in training, sequential sampling at
  inference. Confidence head: sigmoid target = per-slot acceptance 1 − TV(q_k, p_k), BCE weighted like CE.
- Loss: decayed weights exp(−k/gamma) over the eval mask; CE on the target-sampled tokens; L1 = Σ|q − p| against the
  target distribution p = softmax(LM head(target final hidden)) at the same position; BCE for the confidence head;
  each micro-batch normalised by its own denominators (official at world size 1, local batch 1), micro-batches
  averaged (= `loss / gradient_accumulation_steps`).
- Optimiser: lr 6e-4, AdamW (betas 0.9/0.999, eps 1e-8, weight decay 0) on fp32 master copies of bf16 params
  (`BF16Optimizer`), grad-norm clip 1.0, `CosineAnnealingWarmupLR` with 4% linear warmup to cosine → 0
  (our closed form matches the official scheduler to 1.6e-9 absolute), no EMA.
- Inference (`deepspec/eval/dspark`): draft KV cache of projected target features, cropped to the context after each
  block forward; bf16 draft; Markov-corrected q sampled left to right; q = softmax(logits) at T=1; DFlash samples
  all slots in parallel; confidence-threshold truncation with eval.py's default threshold 0.0 (= full block).

## Differences (and why)
| # | official | here | why |
|---|---|---|---|
| 1 | target = Qwen3 (36 layers, H 2560) | Sigma-distill-spec-3B (26 layers, H 3072, V 131072) in AR mode | task |
| 2 | target embedding / LM head copied into the draft and frozen | Sigma's `encoder.embed_tokens` / `ar_head` used directly (frozen, shared, not saved) | same function; saves 0.8B duplicated params |
| 3 | `target_layer_ids` [1,9,17,25,33] (36 layers) | [1,6,12,18,23] | the official lists follow z-lab DFlash's `build_target_layer_ids` (round(1 + i·(L−4)/4); gives [1,9,17,25,33] for 36 and [1,10,19,28,37] for 40 layers); same rule for L=26 |
| 4 | block_size 7 | 32 | protocol: max draft 32 for every method. Training blocks have 32 slots (the anchor slot predicts the 1st draft), inference proposes 32 drafts |
| 5 | mask_token_id 151669 (an unused Qwen3 vocabulary row) | 16 (`<SPECIAL_16>`) | Sigma has no mask token; a reserved, never-trained special token that never occurs in the 50k training rows plays the same role (frozen target embedding of an unused id) |
| 6 | RoPE from a deepcopy of the target config (HF `Qwen3RotaryEmbedding`) | Sigma's own RoPE (its YaRN inv_freq and attention scaling, `model.encoder.rotary_emb`), computed in fp32 | the draft gets the target's RoPE geometry, as in the official deepcopy; HF's yarn would interpret Sigma's rope dict differently from Sigma's own code |
| 7 | flex_attention + BlockMask (train), SDPA (eval) | SDPA with a dense bool mask (train), SDPA (eval) | same mask_mod; parity: fp32 rel err ≤ 6e-7, bf16 ≤ 8e-3 (kernel rounding) |
| 8 | 512 anchors per sequence sampled inside `forward()` with `torch.rand`, anchor and anchor+1 must be assistant tokens; up to 4096 tokens per sequence | our shared sampler (`scd.data.sample_anchors`, seeded per step): 16 blocks per row; first drafted position uniform in the reply, so the anchor may be the last prompt token (a real first-round situation at inference) | protocol: same batches as CD5 / every block method |
| 9 | global batch 512 sequences (local 1 × grad accumulation), 10 epochs (~26k steps for Qwen3-4B data) | 8 rows × 16 blocks per step, 60k steps | protocol (equal budget for all methods). Official lr 6e-4 kept although our batch has ~2000× fewer blocks per step; the short run shows it is stable (see gates) |
| 10 | training data: target-regenerated replies to the DeepSpec prompt mix | Sigma's own T=1 replies to WildChat-writing prompts (50k rows), replies only | protocol; both are on-policy target samples |
| 11 | target features from a cache (or our online trainer) via HF `output_hidden_states` / hooks | online `FeatureTap` hooks on a clean causal Sigma pass every step | protocol (no disk cache). Equivalent: layer outputs = `hidden_states[l+1]`, last hidden = final-normed |
| 12 | `loss_decay_gamma` 4 for block 7 | kept 4 for block 32 | no official value for block 32; kept the official number (the z-lab DFlash paper uses larger gamma for larger blocks, e.g. 7 for 16, so this may underweight slots ≳ 8; it only matters for long accepted runs) |
| 13 | FSDP (no_shard) + `torch.compile` | plain single-GPU eager | no numeric difference intended |
| 14 | DSpark eval returns an empty proposal when the confidence of slot 0 is below the threshold | at least 1 draft | our loops need n ≥ 1; only relevant for threshold > 0 (default is 0) |
| 15 | official loss at world size W>1 normalises W rows jointly per micro-step | per row | identical to the official run at 1 GPU; the 1-GPU form is the clean reference |

Nothing else differs. The inference procedure is the official one; DSpark's dynamic draft length (confidence
truncation) is available via `ckpt?thr=x` but off by default, as in DeepSpec's eval.py (the unmodified eval.py at its default
reproduced the paper's tau in our earlier check; the confidence head is used by the batched SGLang scheduler).

## Gate results (2026-12-07, A100-80GB, short runs = 1000 steps with their own 4%-warmup cosine schedule)
1. Parity vs the original DeepSpec modules (`parity.py`, small random Qwen3 config, same weights / inputs, anchors
   incl. blocks running past the row end): train forward, loss (official per micro-batch, averaged) and every grad;
   inference over 5 rounds of growing context through the official `forward_dspark_draft_block` + DynamicCache; Markov
   step logits; confidence.
   - fp32: logits rel 4e-7, loss rel 8e-8, worst grad rel 6e-7 (DSpark) / 9e-7 (DFlash), inference hidden rel 4-5e-7,
     Markov logits / confidence exact; target ids and eval mask identical.
   - bf16: logits rel 5.6e-3 (flex vs SDPA kernels), loss rel 3e-5 (DSpark) / 1e-6 (DFlash), worst grad rel 2.7e-2 /
     1.4e-2, inference block hidden bit-identical (both SDPA).
   - LR schedule: max |official − ours| 1.6e-9 (1000 steps; float noise of the recursive form), 4e-13 (60k).
2. Short runs (bl-{dspark,dflash}-dev1k): DSpark loss 3.75 → 2.56 (CE 9.9 → 7.0, L1 1.96 → 1.73, slot-0 acceptance
   0.02 → 0.17, tau_prob 1.02 → 1.20); DFlash CE 9.38 → 6.76 (slot-0 acceptance 0.02 → 0.15). Step 0.50 s (DSpark),
   0.47 s (DFlash), 34 / 33 GB peak. Learning is slow (from-scratch 5×3072 layers, 128 blocks per step).
3. Lossless (NS 4000; AR control 35.1): DSpark shared 25.1 / 35.7 / 35.4, native 36.1 / 34.7 / 32.3;
   DFlash shared 48.0 / 35.0 / 40.8, native 35.0 / 41.6 / 43.9 (token1 vs p / token2 / token3 vs AR).
4. Smoke (prompts 0:5, seed 0, 1k-step ckpts; AR 39 tok/s on this node): DSpark AL 1.28 shared (draft 14.9 ms) /
   1.19 native (round 41.4 ms); DFlash AL 1.19 shared (draft 7.2 ms) / 1.16 native (round 33.6 ms). DSpark's extra
   ~7.7 ms is the official 32-step Python Markov sampling loop (launch-bound; a fused / CUDA-graph version as in
   DeepSpec's SGLang path would be much cheaper).
5. `compute.json`: DSpark 696.3M trainable / 1501.6M total (incl. 805.3M frozen Sigma embed + AR head), 70.1 TFLOP per
   step; DFlash 629.2M / 1434.5M, 69.2 TFLOP per step (41.1 TFLOP of each is the frozen Sigma forward); 1 GPU.
- Resume: 40 steps straight vs 25 + resume from step 20 match to bf16 noise (loss at 40: 2.70810 vs 2.70813).
