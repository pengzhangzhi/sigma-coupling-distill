# Speculative-decoding baselines on Sigma

Question: does the coupling-distilled continuous drafter (CD5) give a better acceptance / latency trade-off than
autoregressive (EAGLE-3), masked-parallel (DFlash), parallel + causal correction (DFlash2), parallel + Markov
correction (DSpark) and continuous flow-map (FlashMap) drafters, trained on the same data for Sigma's AR verifier?

## Fixed setting (all methods)

| | |
|---|---|
| Verifier | `nvidia/Nemotron-Labs-Sigma-distill-spec-3B`, AR head, bf16 |
| Train data | on-policy WildChat-writing: Sigma AR samples at T=1 (`onpolicy_train_25k{,_b}.pt`, 50k rows); held-out `onpolicy_heldout.pt` |
| Budget | 60k steps, global batch 8 rows; block methods 16 blocks/row (= CD5); max draft 32 |
| Eval | first 100 held-out prompts x 3 paired seeds, T=1, top-p 1, bs 1, <=512 new tokens, EOS stop |
| Hardware | **all final timing on the 8x A100-80GB DGX** (AR / Sigma / CD5 rebenchmarked there). Training: DFlash, DFlash2, EAGLE-3 on A100; DSpark, FlashMap (and CD5, earlier) on H200 after A100 preemption, so GPU-h carry the GPU type and FLOPs are the comparable compute axis |
| Real AL | tokens committed per round incl. the bonus token, measured in the real loop |

## Loops (`common/loop.py`)

One drafter interface: `draft(ctx, gen) -> (d [n<=32], q [n,V])`, with q[j] the exact distribution d[j] was drawn
from (it may depend on d[:j]). Every method runs in both loops:

- **shared_loop** (main table): Sigma's own loop: draft, verify the n drafts, accept / resample, then encode the bonus token separately. Identical for every method, so it isolates drafter quality.
- **native_loop** (extra column): DFlash / EAGLE-style: the bonus becomes the pending anchor and is verified with the next round's drafts in one Sigma pass. Only for drafters that do not need Sigma's features of the anchor token. CD5 and Sigma need them, so they have no native number.

Checks (`common/check_loop.py`):
- shared_loop reproduces `scd.spec.spec_sample` token-for-token for CD5 and Sigma.
- native_loop reproduces the earlier canonical-DFlash loop.
- Captured features match a full re-encode.
- Both loops are lossless with a dependent, variable-length toy drafter.

`common/lossless.py` is the per-drafter chi-square gate. `common/bench.py` is the sharded real-loop benchmark that produces every table column.

## Methods

| Method | Source | Notes |
|---|---|---|
| DFlash | DeepSpec `Qwen3DSparkModel` with markov_rank=0, no confidence head (reproduces the DFlash paper) | Also kept: our earlier DFlash-objective run on CD5's architecture (`dflash_ours`) |
| DSpark | DeepSpec (DSpark: Markov head + confidence head) | Same port as DFlash |
| DFlash2 | z-lab `dflash` (architecture only; training recipe reconstructed from the paper, see `dflash2/DIFFERENCES.md`) | DFlash backbone + causal candidate selector, trained jointly |
| EAGLE-3 | DeepSpec EAGLE-3 (official design: 1 decoder layer, fused low/mid/high features, training-time test) | Real parameter count reported (not scaled to ~580M) |
| FlashMap | github.com/al-jshen/flashmap | Flow teacher trained 60k steps, then flow-map distillation on top (extra compute reported); 1-step and 2-step drafting |
| Sigma self-spec | reference | |
| CD5 | `cd5_tv_60k.pt` (unchanged) | |

Every port has a `DIFFERENCES.md` listing each deviation from the official code and why.

## Results (`common/report.py` -> `results/`)

Shared loop (Sigma's loop, bonus encoded separately) unless noted; 300 (prompt, seed) pairs; GPU ['NVIDIA A100-SXM4-80GB']; AR 39.2 tok/s.

| Method | Trainable params | Train GPU-h | Real AL ↑ (mean ± sd over 3 seeds) | Drafts / round | Draft ms ↓ | Round ms ↓ | Tok/s ↑ | Speedup ↑ [95% CI] | Native loop: AL / round ms / speedup |
|---|---|---|---|---|---|---|---|---|---|
| AR | — | — | 1.00 | — | — | 25.5 | 39.2 | 1.00× | — |
| EAGLE-3 (chain, 7 drafts) | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| DFlash | 629M | 8.2 (A100) | 2.51 ± 0.06 | 32 | 7.2 | 59.3 | 42.3 | 1.08× [1.02, 1.15] | 2.50 / 33.7 / 1.89× |
| DFlash2 | 721M | 9.8 (A100) | 2.48 ± 0.13 | 32 | 12.9 | 65.5 | 37.9 | 0.97× [0.92, 1.02] | 2.63 / 40.0 / 1.68× |
| DSpark | 696M | 3.8 (H200) | 2.79 ± 0.05 | 32 | 15.1 | 67.7 | 41.3 | 1.05× [1.00, 1.11] | 2.69 / 42.2 / 1.63× |
| FlashMap (1-step) | 483M | 9.4 (H200) | 1.82 ± 0.05 | 32 | 18.4 | 70.6 | 25.8 | 0.66× [0.62, 0.70] | 1.90 / 45.0 / 1.08× |
| FlashMap (2-step) | 483M | 9.4 (H200) | 1.86 ± 0.03 | 32 | 30.7 | 82.8 | 22.5 | 0.57× [0.54, 0.62] | 1.87 / 57.3 / 0.83× |
| Sigma self-speculation | — | — | 4.23 ± 0.14 | 32 | 26.6 | 78.5 | 53.9 | 1.38× [1.29, 1.48] | — |
| Ours (CD5) | 582M | 5.2 (H200) | 3.20 ± 0.07 | 32 | 6.5 | 58.4 | 54.9 | 1.40× [1.34, 1.47] | — |

Extra rows:

| Method | Trainable params | Train GPU-h | Real AL ↑ (mean ± sd over 3 seeds) | Drafts / round | Draft ms ↓ | Round ms ↓ | Tok/s ↑ | Speedup ↑ [95% CI] | Native loop: AL / round ms / speedup |
|---|---|---|---|---|---|---|---|---|---|
| DFlash objective on CD5's architecture (earlier run) | — | — | 2.44 ± 0.06 | 32 | 6.1 | 58.1 | 42.0 | 1.07× [1.03, 1.13] | 2.49 / 32.5 / 1.95× |
| FlashMap 1-step, ckpt chosen on validation (distill 12k) | 483M | 9.4 (H200) | 2.33 ± 0.06 | 32 | 18.5 | 70.6 | 33.1 | 0.84× [0.80, 0.89] | 2.34 / 45.1 / 1.33× |
| FlashMap 2-step, ckpt chosen on validation (distill 12k) | 483M | 9.4 (H200) | 2.24 ± 0.10 | 32 | 30.7 | 82.9 | 27.0 | 0.69× [0.65, 0.73] | — |
| FlashMap flow teacher, 1 Euler step (no distillation) | — | — | 2.34 ± 0.09 | 32 | 18.2 | 70.3 | 33.3 | 0.85× [0.81, 0.90] | — |

![AL vs latency](results/al_vs_latency.png)
![acceptance by position](results/accept_by_position.png)
![AL vs compute](results/al_vs_compute.png)

Findings:
- **Drafter quality (shared loop, same loop for all):** CD5 has the highest real AL of the trained drafters (3.20 vs 2.79 DSpark, 2.51 DFlash, 2.48 DFlash2, 1.8-1.9 FlashMap) and the cheapest draft (6.5 ms). Its gain comes from draft position 1 (P(accept)=0.81 vs 0.28-0.58); at positions 2-12 its conditional acceptance is *lower* than the baselines'.
- **Speedup:** in the shared loop CD5 is the only trained drafter clearly above AR (1.40x; Sigma self-spec 1.38x). With the native loop (bonus token verified together with the next drafts, saving one Sigma pass per round) DFlash reaches 1.89x, DFlash2 1.68x, DSpark 1.63x. CD5 conditions on Sigma's features of the anchor token, so it cannot use that loop as built: the 1.40x vs 1.89x gap is a loop difference, not drafter quality.
- **FlashMap:** flow-map distillation lowers real AL as it trains (2.29 at 12k -> 1.80 at 36k) while its KL keeps falling. The 1-step flow teacher with no distillation (2.34) is as good as the validation-selected checkpoint.
- **Compute:** CD5's 60k steps are ~5.3e18 FLOPs including its frozen Sigma teacher pass, vs ~4.2e18 for DFlash. No baseline curve reaches CD5's AL at any checkpoint (see AL vs compute).
- DFlash2 is noisy between checkpoints (2.73 at 50k, 2.38 at 60k, 1 seed); the 3-seed final is 2.48.
