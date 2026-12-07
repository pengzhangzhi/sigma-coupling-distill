"""Gate 5: params and FLOPs per training step (fwd+bwd incl. the frozen Sigma forward) for DSpark and DFlash, measured
with torch.utils.flop_counter.FlopCounterMode on the first N training batches of the real batch stream (same rows /
anchors as train.py at steps 0..N-1); step time is read from the short runs' train.jsonl.

  python baselines/dspark/compute.py [--n 8]  -> baselines/dspark/compute.json
"""
import argparse
import json
import os
import random
import statistics
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from baselines.common.loop import FeatureTap  # noqa: E402
from baselines.dspark.model import dspark_loss  # noqa: E402
from baselines.dspark.sigma_draft import build_draft, make_cfg  # noqa: E402
from scd.data import load_rows, pad_batch, sample_anchors  # noqa: E402
from scd.sigma import clean_pass, load_sigma  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=8)
p.add_argument("--runs_dir", default=os.environ.get("SCD_RUNS", "runs"))
a = p.parse_args()
torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma()
rows = [r for r in load_rows("onpolicy_train_25k.pt,onpolicy_train_25k_b.pt") if r[0].numel() - r[1] >= 48]
res = {}
for variant in ["dspark", "dflash"]:
    cfg = make_cfg(model, variant)
    torch.manual_seed(0)
    d = build_draft(model, cfg).train()
    params = [x for x in d.parameters() if x.requires_grad]
    tap = FeatureTap(model, cfg["target_layer_ids"])
    rng, fl, fl_sigma, toks = random.Random(0), [], [], []
    for step in range(a.n):
        batch = [rows[i] for i in rng.sample(range(len(rows)), 8)]
        g = torch.Generator().manual_seed(step)
        anchors = torch.stack(sample_anchors(batch, 16, g, need_full_block=False)).cuda() - 1
        ids = pad_batch([r[0] for r in batch])
        T = ids.shape[1]
        pos = torch.arange(T, device="cuda")[None]
        lens = torch.tensor([r[0].numel() for r in batch], device="cuda")[:, None]
        plen = torch.tensor([r[1] for r in batch], device="cuda")[:, None]
        lm = ((pos >= plen) & (pos < lens)).float()
        with FlopCounterMode(display=False) as fc_s:
            with torch.no_grad():
                _, h = clean_pass(model, ids)
                feats = tap.pop()
        with FlopCounterMode(display=False) as fc_d:
            out = d(ids, feats, lm, anchors, torch.ones_like(anchors, dtype=torch.bool), h)
            loss, _ = dspark_loss(out, cfg)
            loss.backward()
        for x in params:
            x.grad = None
        fl_sigma.append(fc_s.get_total_flops()); fl.append(fc_s.get_total_flops() + fc_d.get_total_flops()); toks.append(ids.numel())
        del out, loss
    tap.close()
    st = None
    jl = os.path.join(a.runs_dir, f"bl-{variant}-dev1k", "train.jsonl")
    if os.path.exists(jl):
        ts = [json.loads(l)["step_time_s"] for l in open(jl)][5:]  # skip warm-up
        st = statistics.median(ts)
    n_tr = sum(x.numel() for x in params)
    n_fr = model.encoder.embed_tokens.weight.numel() + model.ar_head.weight.numel()
    res[variant] = {
        "trainable_params": n_tr, "frozen_params_sigma_embed_and_ar_head": n_fr, "total_drafter_params": n_tr + n_fr,
        "flops_per_step": statistics.mean(fl), "flops_per_step_sigma_forward": statistics.mean(fl_sigma),
        "flops_per_step_drafter_fwd_bwd": statistics.mean(fl) - statistics.mean(fl_sigma),
        "flops_measured_on": f"first {a.n} batches of the training stream (8 rows x 16 blocks x 32 slots, padded T mean "
                             f"{statistics.mean(toks) / 8:.0f})",
        "step_time_s": st, "step_time_source": f"median of bl-{variant}-dev1k train.jsonl (A100-80GB, 1 GPU)", "n_gpus": 1,
        "note": "trainable = 5 Qwen3-style layers + fc + norms (+ DSpark: Markov W1/W2 rank 256 + confidence head); "
                "frozen = Sigma's embed_tokens and ar_head, shared with the verifier (not stored in the checkpoint)",
    }
    print(variant, json.dumps(res[variant], indent=1), flush=True)
    del d
    torch.cuda.empty_cache()
json.dump(res, open(os.path.join(ROOT, "baselines", "dspark", "compute.json"), "w"), indent=1)
