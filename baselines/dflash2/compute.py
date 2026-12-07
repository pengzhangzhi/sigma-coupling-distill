"""Gate 5: parameter counts and FLOPs per training step (fwd+bwd, incl. the frozen Sigma forward) -> compute.json.

  python baselines/dflash2/compute.py [--step_time S]   (step time from the short run's train.jsonl)
"""
import argparse
import json
import os
import random
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from baselines.common.loop import FeatureTap  # noqa: E402
from baselines.dflash2.model import build_draft, train_batch  # noqa: E402
from scd.data import load_rows, pad_batch, sample_anchors  # noqa: E402
from scd.sigma import load_sigma  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--step_time", type=float, default=None)
p.add_argument("--n", type=int, default=3, help="batches averaged for FLOPs (rows differ in length)")
a = p.parse_args()

torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma()
d = build_draft(model.config).cuda().float()
tap = FeatureTap(model, d.target_layer_ids)
rows = [r for r in load_rows("onpolicy_train_25k.pt,onpolicy_train_25k_b.pt") if r[0].numel() - r[1] >= 48]
rng = random.Random(0)
cnt = lambda ps: sum(x.numel() for x in ps)  # noqa: E731
sel = cnt(d.candidate_selector.parameters())
conv = sum(cnt(l.attention_conv.parameters()) + cnt(l.mlp_conv.parameters()) for l in d.layers)
trainable = cnt(d.parameters())
frozen_shared = model.encoder.embed_tokens.weight.numel() + model.ar_head.weight.numel()
flops, toks = [], []
for s in range(a.n):
    batch = [rows[i] for i in rng.sample(range(len(rows)), 8)]
    anchors = torch.stack(sample_anchors(batch, 16, torch.Generator().manual_seed(s), need_full_block=False)).cuda()
    ids = pad_batch([r[0] for r in batch])
    lens = torch.tensor([r[0].numel() for r in batch], device="cuda")
    fc = FlopCounterMode(display=False)
    with fc:
        loss, _ = train_batch(model, d, ids, lens, anchors, tap, 7.0)
        loss.backward()
    d.zero_grad(set_to_none=True)
    flops.append(fc.get_total_flops())
    toks.append(int(lens.sum()))
out = {
    "method": "dflash2",
    "params_trainable": trainable,
    "params_backbone_incl_fc_conv": trainable - sel,
    "params_conv": conv,
    "params_candidate_selector": sel,
    "params_frozen_shared_with_sigma": frozen_shared,
    "params_total_drafter_incl_frozen_embed_and_ar_head": trainable + frozen_shared,
    "flops_per_step": sum(flops) / len(flops),
    "flops_per_step_samples": flops,
    "tokens_per_step_samples": toks,
    "global_batch": "8 rows x 16 blocks x (anchor + 32 slots)",
    "step_time_s": a.step_time,
    "n_gpus": 1,
    "gpu": torch.cuda.get_device_name(),
}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "compute.json"), "w"), indent=1)
