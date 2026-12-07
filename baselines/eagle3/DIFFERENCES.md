# EAGLE-3 on Sigma: differences from the official code

Official reference: DeepSpec EAGLE-3 (`/work/zp70/DeepSpec` @ 005e03b): `deepspec/modeling/eagle3/{common,loss}.py`,
`deepspec/modeling/eagle3/qwen3/{config,modeling}.py`, `deepspec/trainer/eagle3_trainer.py`, `config/eagle3/*.py`,
`deepspec/eval/eagle3/evaluator.py`. Cross-checked against SafeAILab/EAGLE @ cb7e084
(`/work/zp70/baseline_src/EAGLE`, `eagle/traineagle3/`, `eagle/model/`). Where the two differ we follow DeepSpec
(the designated official code); the SafeAILab choice is listed for reference.

Files: `model.py` (draft head + TTT loss port), `train.py`, `drafter.py` (loop interface), `parity.py` (gate 1),
`compute.json`.

## Kept as in DeepSpec
- Architecture: `Qwen3Eagle3Model` with 1 draft decoder layer (`draft_num_hidden_layers=1`). The layer reads
  cat(input_layernorm(embed(token)), hidden_norm(hidden)) [2H]. It has Qwen3 attention with q_norm/k_norm, a SwiGLU
  MLP, and its own final norm. `fc` maps 5 fused target-layer outputs to H. All dims are the target's (DeepSpec
  deep-copies the target config): H=3072, 32 heads / 8 KV heads, head_dim 128, MLP 9216, eps 1e-5. Init: Linear
  N(0, 0.02), norms 1. Parameter names match the official module, so state dicts load across.
- Embedding and LM head: the target's, frozen (DeepSpec `initialize_embeddings_and_head(freeze=True)`). Here they are
  Sigma's `encoder.embed_tokens` and `ar_head`, used by reference and not saved in checkpoints.
- **Full vocabulary**: DeepSpec has no reduced draft vocabulary (no d2t/t2d), so q is a full 131072-way softmax and needs
  no zero-padding.
- Target layers: DeepSpec's rule takes 5 layers from 1 to N-3, evenly spaced (Qwen3 36L: 1,9,17,25,33; 40L:
  1,10,19,28,37). For Sigma's 26 layers that gives **1, 7, 12, 18, 23** (1 + 5.5k, rounded half up). These are layer
  OUTPUTS (`hidden_states[l+1]`), via `FeatureTap`.
- Training-time test: `ttt_length=7`, step weight `0.8^k`, and DeepSpec's TTT attention mask. Step k at position i
  sees step-0 keys at positions <= i plus the keys of steps 1..k at position i, with RoPE position i+k.
- Loss: soft cross-entropy against the target distribution softmax(ar_head(final normed hidden)) at T=1, with
  `local_mean` normalization. Each row's loss is summed over its valid positions and divided by the row's length;
  rows are then averaged (DeepSpec at local_batch_size=1). The fused Triton kernel is replaced by an equivalent chunked
  autograd function (same math: the backward is (softmax(draft) - target) times the weight).
- Optimizer: DeepSpec `BF16Optimizer`. bf16 weights with an fp32 master copy, AdamW(lr 6e-4, weight_decay 0, torch
  default betas/eps), linear warmup over 4% of steps ((s+1)/W), then cosine to 0, grad-norm clip 1.0. No EMA (DeepSpec
  has none).
- Inference: the chain drafting of `Qwen3Eagle3Evaluator._propose`. Default chain depth = `max_proposal_tokens =
  ttt_length = 7`, and the chain stops early after drafting EOS. The draft cache is built the same way as
  `_init_context` / `_update`: an entry for (features of token i, embedding of token i+1).

## Deviations (and why)
1. **Batch / steps** (protocol): 60k steps at a global batch of 8 rows, against DeepSpec's 512 sequences x 10 epochs.
   The lr 6e-4 and warmup ratio are kept unchanged (the brief says to keep the official lr and schedule). This means a
   tuned-for-512 lr at batch 8; the 1000-step dev run showed no instability.
2. **Loss positions**: DeepSpec trains position i (feature i, token i+1, predicting token i+2) when `loss_mask[i]` is
   set, i.e. when token i is an assistant token. It also trains one target past the last token (p after the last
   token). We train position i exactly when **token i+2 is a reply token** (P <= i+2 <= L-1). This covers "all reply
   positions": it includes the first two reply tokens, which in our loops are drafted from the prompt end in the first
   round, and it drops the post-sequence target. TTT step k uses the same mask shifted by k (as in DeepSpec), so every
   supervised (step, position) pair targets a real reply token.
3. **Target features online**: a frozen Sigma clean pass runs every step (protocol). DeepSpec reads them from a disk
   cache; the values are the same.
4. **Draft layer family**: DeepSpec only ships Qwen3 and Gemma4 draft layers. Sigma is Llama/Mistral-style (no
   q/k-norm). We use the Qwen3 layer (with q_norm/k_norm) at Sigma's dims, so that parity with the official module
   is exact. SafeAILab's Llama EAGLE-3 layer is the same minus the two head-dim RMSNorms (256 params).
5. **RoPE**: the target's (DeepSpec copies the target config), i.e. Sigma's YaRN rotary module. Sigma's llama-4
   query scaling is the identity below 16384 tokens and is omitted.
6. **Attention kernel**: SDPA with an explicit boolean TTT mask, instead of flex_attention. The math is the same
   (parity gate).
7. **Training data**: on-policy Sigma T=1 replies, all 48,899 rows with >= 1 reply token. Batches are sampled as in
   `scripts/train.py` (random.Random(0), replayed on resume). DeepSpec uses ShareGPT/UltraChat-style data with
   fixed epochs.

## SafeAILab EAGLE-3 vs DeepSpec (we follow DeepSpec)
| | DeepSpec (used) | SafeAILab EAGLE-3 |
|---|---|---|
| fused layers | 5 (1 .. N-3) | 3 (low/mid/high: 2, N/2, N-3) |
| draft vocab / head | full vocab, target head frozen | 32k most frequent tokens (d2t/t2d), trainable head; positions whose target argmax is outside the draft vocab are masked |
| lr / schedule / clip | 6e-4, 4% warmup + cosine, clip 1.0, AdamW default betas | 5e-5, 12k-step warmup + linear decay, clip 0.5, betas (0.9, 0.95) |
| TTT | length 7, decay 0.8 | length 7, decay 0.8 |
| inference | chain of ttt_length tokens | dynamic tree (depth 7, top-k 10, 60 tokens) |

## Tree drafting (stretch goal): not built
DeepSpec's evaluator has **no tree drafting**. It is chain-only, with Leviathan verification in
`verify_draft_tokens`. The brief allows a tree only if the official evaluator has a lossless T=1 tree verification, so
none is built. For reference, SafeAILab's EAGLE does have one (`eagle/model/utils.py:evaluate_posterior`, T>0 branch).
The candidates are deterministic (top-k of the draft), so it accepts a child x with probability p(x) (q=1). On
rejection it sets p(x)=0, renormalizes, and tries the next sibling; the bonus token comes from the renormalized
residual. This sequential rejection over distinct deterministic candidates is lossless. Porting it would need:
(a) a tree interface in the shared loops (the current one takes a single chain `d, q`); (b) tree-attention
verification in Sigma, meaning one `_encode_clean` over the tree's tokens with an ancestor mask and per-node positions,
followed by cache compaction to the accepted path; (c) EAGLE-2-style dynamic tree expansion in the drafter (top-k=10
per node for depth 7, reranked to 60 nodes). Each round would verify **60 tokens** (SafeAILab default `total_token=60`;
59 drafted + root) instead of 7.

## Gates (before the 60k launch)
1. **Parity** (`parity.py`, job 63399835). The official `Qwen3Eagle3Model` and `compute_eagle3_loss` are imported
   unmodified from /work/zp70/DeepSpec and use flex_attention plus the fused Triton loss. They are compared with the
   port on a small config, all 7 TTT steps:
   - fp32, B=1: step-0 hidden rel err 5.1e-8; loss 22.684422 (official) vs 22.684422 (port); max grad rel err 8.9e-7.
   - fp32, B=2 (padded): 5.1e-8; 19.591290 vs 19.591290; 8.2e-7.
   - bf16, B=1: 1.2e-3; 22.684425 vs 22.684422; 7.8e-3.
   - bf16, B=2: 1.3e-3; 19.591278 vs 19.591284; 7.9e-3. The bf16 gaps are rounding only.
   - Inference drafter vs the TTT training forward, on Sigma with random draft weights and the chain teacher-forced: TV
     per chain position is 0.0013-0.0017 (bf16), identical for the shared- and native-loop feature layouts. The
     incremental draft cache matches a fresh prefill (same tokens, max TV 1.4e-3).
2. **Short run** (`bl-eagle3-dev`, job 63399906, 1000 steps of the 60k schedule, so lr is still warming up and reaches
   2.5e-4). Loss fell from 34.9 to 17.9. Held-out tau_prob (DeepSpec expected accept length at depth 7) rose from
   1.02 to 1.20 (step 500) to 1.32 (step 1000). Held-out per-step accept at step 1000: 0.25, 0.20, 0.17, 0.16, 0.15,
   0.13, 0.12. Step time 1.10 s (median).
3. **Lossless** (step-1000 checkpoint, NS=4000, AR control token1 35.1):
   - shared_loop: chi2 token1 35.3 | token2 32.4 | token3 31.4.
   - native_loop: chi2 token1 37.7 | token2 41.2 | token3 42.4.
4. **Smoke bench** (prompts 0:5, seed 0, step-1000 checkpoint, AR 38.9 tok/s):
   - shared: AL 1.346, draft 14.9 ms/round (7 tokens).
   - native: AL 1.169, draft 14.8 ms/round.
5. `compute.json`: 182.46M trainable parameters (987.75M including Sigma's frozen embedding and head);
   1.313e14 FLOPs/step (on a batch with 3692 reply targets; mean ~3100); 1.10 s/step on 1 A100.

## Chain depth
**7**, the official default (DeepSpec `max_proposal_tokens = ttt_length = 7`; SafeAILab's tree depth is also 7). It was
not tuned. `build(model, "ckpt?depth=K")` exists for a possible later tune on held-out prompts 100:130 only.
The draft chain is trained for 7 steps, so depths above 7 are extrapolation.

## Runs
- 60k: `$SCD_RUNS/bl-eagle3-60k` (job 63405646, 1x A100, -t 3-00:00:00). It resumes from `latest.pt` on resubmit;
  `step-{10000..60000}.pt` are loadable by `drafter.build`.
- dev: `$SCD_RUNS/bl-eagle3-dev/step-1000.pt` (gates 2-4).
- diagnostic: `bench --name eagle3_diag_tune100_130` (job 63405647, step-1000 checkpoint, prompts 100:130, shared vs
  native AL). Its only purpose is to check that the native-vs-shared AL gap in the 5-prompt smoke bench is noise.
