# Adding a baseline (brief shared by every port)

## Where things are
- Repo: /work/zp70/sigma-coupling-distill (public). Your code goes ONLY in `baselines/<method>/`. Do not edit `scd/`,
  `scripts/`, `baselines/common/`, or other methods' folders. If you need a harness change, describe it in your report.
  Do not git commit/push (the coordinator does); do not touch anything in /work/zp70/sigma_cd/runs except your own
  `bl-<method>-*` run dirs; never cancel jobs you did not submit.
- Env (every job): see `baselines/common/a100.sbatch` (source /work/zp70/sigma_cd/env.sh; SCD_DATA, SCD_SIGMA, SCD_RUNS;
  python is $PY = torch 2.9.1, transformers 4.57.3 -- Sigma's remote code needs 4.5x). Do not pip-install into this env;
  port/vendor the official code instead. Compute nodes are offline (HF_HUB_OFFLINE=1); the login node has internet
  (git clone official repos into /work/zp70/baseline_src/<name>).
- Sigma API (`scd/sigma.py`): `load_sigma()`, `clean_pass(model, ids)` (causal pass over a padded batch -> cache, final
  normed hidden), `new_cache`, `run_layers`. Sigma = 26 layers, H=3072, V=131072, `model.encoder.embed_tokens`,
  `model.encoder.layers[i](hidden, cos, sin, storage_positions, attn_mask, cache, cache_mode)`, `model.encoder.norm`,
  `model.ar_head` (= the verifier LM head; p = softmax(ar_head(h)) at T=1). Target features of any layers: wrap a clean
  pass in `baselines.common.loop.FeatureTap(model, layers)` and `.pop()` -> [B, T, len(layers)*H] (layer OUTPUTS).
- Data (`scd/data.py`): `load_rows("onpolicy_train_25k.pt,onpolicy_train_25k_b.pt")` (50k rows of (ids, prompt_len);
  replies are Sigma AR samples at T=1), held-out `onpolicy_heldout.pt`. Train only on reply positions. Mirror
  `scripts/train.py` for batching (global batch 8 rows/step, `sample_anchors`, 16 blocks/row for block drafters, seeded
  per step) and resumability. Our earlier DFlash-objective trainer on Sigma: /work/zp70/sigma_cd/src/train_dflash.py.

## Protocol
- 60k optimizer steps at global batch 8 rows (block methods: 16 anchors x 32 slots per row, same as CD5). Max draft
  length 32. Keep the official recipe otherwise (lr, schedule, init, losses, layer-feature choice scaled to 26 layers);
  every deviation goes in `baselines/<method>/DIFFERENCES.md` with the reason.
- Verifier frozen; target features computed online each step (no cache on disk).
- Eval prompts 0:100 (`eval_prompts(tok, 100)`) are the TEST set: never tune on them. Tune inference knobs (if any)
  on held-out prompts 100:130 (`eval_prompts(tok, 130)[100:]`).

## Interface you must provide
`baselines/<method>/drafter.py` with `build(model, ckpt_path) -> drafter` following the docstring of
`baselines/common/loop.py`: attributes `feat_layers`, `native`, method `draft(ctx, gen) -> (d [n<=32], q [n,V])`
(optional `reset(ctx)`). q[j] must be the exact full-vocab distribution d[j] was sampled from (zeros allowed), using
`gen` for all randomness. Handle your own incremental state (ctx.ids grows; drafts get rejected; resync by length).
If the drafter never needs Sigma's features/cache of the anchor (= last committed token), set native=True.

## Gates before the 60k launch (report every number)
1. Parity with the official code: same weights + same inputs -> same outputs (forward and loss) on a small config,
   importing the official module from its repo path. If impossible, say why and what you checked instead.
2. A short run (~500-1000 steps, 1 GPU) whose loss falls sensibly; include step time.
3. `python baselines/common/lossless.py py:baselines.<method>.drafter:<ckpt>` (and `--native` if native) -> all chi2
   values look like chi2_40 (~40 +- 9).
4. Smoke bench on the short-run checkpoint, both loops:
   `python baselines/common/bench.py --name <method>_smoke --prompts 0:5 --seeds 0 <m>=py:baselines.<method>.drafter:<ckpt> <m>_nat=py:...@native`
   then `--summarize`; report AL and draft ms.
5. `baselines/<method>/compute.json`: trainable and total drafter params, FLOPs per training step measured with
   `torch.utils.flop_counter.FlopCounterMode` (fwd+bwd incl. the frozen Sigma forward), step time, n_gpus.

## Jobs
`sbatch -J bl-<method>-<what> --gres=gpu:nvidia_a100-sxm4-80gb:<N> -t <time> --export=ALL,CMD='<command>' baselines/common/a100.sbatch`
(logs: /work/zp70/sigma_cd/logs/baselines/). The node is the 8x A100 DGX; the partition can be preempted, so training
must resume from `latest.pt`. Stay within your GPU allocation (check `squeue -u zp70`); dev jobs: 1 GPU, short.
Run dir: $SCD_RUNS/bl-<method>-60k with `step-{10000,...,60000}.pt` loadable by `build`, `latest.pt`, `train.jsonl`.
Final timing is done by the coordinator, all methods interleaved; you only launch training and stop.
