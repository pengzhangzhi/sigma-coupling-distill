"""FLOPs per training step of CD5 (scripts/train.py recipe), measured like the baselines: FlopCounterMode over full
steps (frozen Sigma clean pass + Sigma's 26-layer teacher draft + student fwd/bwd) on the first 3 batches of the stream.
Writes baselines/results/cd5_compute.json."""
import json, os, random, sys
import torch
from torch.utils.flop_counter import FlopCounterMode
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from scd.data import load_rows, pad_batch, sample_anchors
from scd.distill import coupling_tv_loss, slot_weights
from scd.sigma import BLOCK, ED, DraftConsts, load_sigma
from scd.student import evenly_spaced_layers, student_from_teacher
torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma(); dc = DraftConsts(model)
rows = [r for r in load_rows("onpolicy_train_25k.pt,onpolicy_train_25k_b.pt") if r[0].numel() - r[1] >= 48]
st = student_from_teacher(model, evenly_spaced_layers(5)).cuda().float()
W = slot_weights(7.0); rng = random.Random(0); fl = []
for step in range(3):
    batch = [rows[i] for i in rng.sample(range(len(rows)), 8)]
    anchors = torch.stack(sample_anchors(batch, 16, torch.Generator().manual_seed(step), need_full_block=False)).cuda()
    ids = pad_batch([r[0] for r in batch])
    z = torch.randn(8, 16 * BLOCK, ED, device="cuda", dtype=torch.float64)
    with FlopCounterMode(display=False) as fc:
        loss, _ = coupling_tv_loss(model, dc, st, ids, anchors, z, W)
        loss.backward()
    fl.append(fc.get_total_flops()); st.zero_grad()
out = {"method": "cd5", "trainable_params": sum(p.numel() for p in st.parameters()), "flops_per_step": sum(fl) / len(fl),
       "flops_per_step_samples": fl, "steps": 60000, "train_gpu_hours": 5.2, "train_gpu": "H200 (0.29 s/step, 1 GPU)"}
json.dump(out, open(os.path.join(ROOT, "baselines", "results", "cd5_compute.json"), "w"), indent=1)
print(out)
