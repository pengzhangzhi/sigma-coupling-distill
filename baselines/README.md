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
| Hardware | **all training and all final timing on the 8x A100-80GB DGX** (H200s full, then in maintenance from Dec 8); AR / Sigma / CD5 rebenchmarked there |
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

## Status

See the table at the bottom (filled in as results land).
