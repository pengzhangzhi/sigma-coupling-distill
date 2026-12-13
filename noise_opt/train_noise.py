"""EXP-003: learn a context-conditioned noise generator in front of a FROZEN CD5.

  z ~ N(0, I) (512 = 32 slots x 16 per block),  h_c = Sigma's final hidden at the position before the block (the
  verifier state the loop already has, 3072-d),  z' = z + f_phi(.),  CD5(z', context) -> 32 token distributions.
  f_phi: 2-layer MLP, input [LayerNorm(h_c) | z] (or one of them), hidden 1024, SiLU, output 512 zero-initialized
  (step 0 == CD5 exactly). Only phi trains; gradients flow through the frozen student and Sigma's input/output maps.

  --mode z    z' = z + f(z)          (variant A: unconditional nonlinear transform)
  --mode h    z' = z + f(h_c)        (variant B: context-dependent shift)
  --mode zh   z' = z + f(z, h_c)     (variant C / D)
  --target ar       weighted TV (gamma 7) to the AR head teacher-forced on the on-policy continuation (A, B, C)
  --target teacher  weighted TV to Sigma's own draft at the ORIGINAL z (coupling distillation; variant D)

Eval every --eval_every steps on the EXP-001/002 held-out 512 blocks with z = z0 (fresh noise, unseen contexts) and
the same MC-AL uniforms, so step 0 equals EXP-002's z0 row (HM 2.732). Adds noise sensitivity: mean per-slot TV between
the student's outputs for two independent noises z0, z1 on the same context (CD5: ~0.05; Sigma: ~0.19).
  python noise_opt/train_noise.py --mode zh --target ar --run C
"""
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

_mine = {"--mode": "zh", "--target_": "ar", "--run": "", "--steps": "10000", "--lr": "1e-4", "--hidden": "1024",
         "--eval_every": "1000", "--bs": "8", "--anchors": "16", "--warmup": "200", "--seed": "0"}
argv, i = sys.argv[1:], 0
while i < len(argv):
    k = "--target_" if argv[i] == "--target" else argv[i]
    _mine[k] = argv[i + 1]; i += 2
cfg = {k.strip("-").rstrip("_"): v for k, v in _mine.items()}
sys.argv = [sys.argv[0], "--target", "ar"]  # noise_opt's own args (eval set + helpers)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_opt as no  # noqa: E402

MODE, TGT = cfg["mode"], cfg["target"]
STEPS, LR, HID, EV, BS, NA = int(cfg["steps"]), float(cfg["lr"]), int(cfg["hidden"]), int(cfg["eval_every"]), int(cfg["bs"]), int(cfg["anchors"])
assert MODE in ("z", "h", "zh") and TGT in ("ar", "teacher") and cfg["run"]
OUT = os.path.join(os.environ.get("NO_RESULTS", "/work/zp70/sigma_cd/results/noise_opt"), "exp003", cfg["run"])
os.makedirs(OUT, exist_ok=True)
json.dump(cfg, open(os.path.join(OUT, "cfg.json"), "w"))
BLOCK, ED, model, dc, st = no.BLOCK, no.ED, no.model, no.dc, no.st
HDIM = model.encoder.norm.weight.shape[0]
torch.manual_seed(int(cfg["seed"]))


class NoiseNet(nn.Module):
    def __init__(self, mode, hid=HID):
        super().__init__()
        self.mode = mode
        din = (512 if "z" in mode else 0) + (HDIM if "h" in mode else 0)
        self.ln = nn.LayerNorm(HDIM) if "h" in mode else None
        self.l1, self.l2 = nn.Linear(din, hid), nn.Linear(hid, 512)
        nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)

    def forward(self, z, h):
        """z [N,512] fp32, h [N,HDIM] -> displacement [N,512]"""
        x = []
        if "z" in self.mode:
            x.append(z)
        if "h" in self.mode:
            x.append(self.ln(h.float()))
        return self.l2(F.silu(self.l1(torch.cat(x, -1))))


net = NoiseNet(MODE).cuda()
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0)
W = no.W
train_rows = [r for r in no.load_rows("onpolicy_train_25k.pt,onpolicy_train_25k_b.pt") if r[0].numel() - r[1] >= BLOCK + NA]
print(f"EXP-003 mode={MODE} target={TGT} | phi params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M | "
      f"train rows {len(train_rows)} | bs {BS} rows x {NA} blocks | lr {LR} steps {STEPS}", flush=True)


def apply(z, hc):
    """z [B, A*32, 16] float64, hc [B, A, HDIM] -> z' float64 (same shape), displacement norm per block."""
    B, A = hc.shape[:2]
    zb = z.view(B * A, 512).float()
    d = net(zb, hc.reshape(B * A, -1))
    return (z.reshape(B * A, 512) + d.double()).view(B, A * BLOCK, ED), d.norm(dim=-1)  # d = 0 -> exactly z


def train_step(step, rng):
    batch = [train_rows[j] for j in rng.sample(range(len(train_rows)), BS)]
    g = torch.Generator().manual_seed(10_000 + step)
    anchors = torch.stack(no.sample_anchors(batch, NA, g, need_full_block=True)).cuda()
    ids = no.pad_batch([r[0] for r in batch])
    B, T = ids.shape
    z = torch.randn(B, NA * BLOCK, ED, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        cache, hfin = no.clean_pass(model, ids)
        hc = hfin.gather(1, (anchors - 1)[..., None].expand(-1, -1, hfin.shape[-1]))
        if TGT == "ar":
            pos = (anchors[..., None] + torch.arange(BLOCK, device="cuda") - 1).reshape(B, -1)
            P = model.ar_head(hfin.gather(1, pos[..., None].expand(-1, -1, hfin.shape[-1]))).float().softmax(-1)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                P = no.draft_logits(model, dc, model.encoder.layers, model.encoder.norm, z, anchors, cache, T).float().softmax(-1)
    zp, dn = apply(z, hc)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lq = no.draft_logits(model, dc, st.layers, st.norm, zp, anchors, cache, T)
    tv = 0.5 * (lq.float().softmax(-1) - P).abs().sum(-1).view(B, NA, BLOCK)
    loss = ((tv * W).sum(-1) / W.sum()).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return {"loss": loss.item(), "tv": tv.mean().item(), "disp": dn.mean().item(), "gn": gn.item()}


EPS1 = torch.randn(len(no.blocks), BLOCK, ED, generator=torch.Generator().manual_seed(99), dtype=torch.float64)


@torch.no_grad()
def evaluate(step):
    net.eval()
    acc, off = {}, 0
    for r in no.row_ids:
        bl = no.by_row[r]
        ids, _ = no.rows[r]
        seq = ids[None].cuda(); T = seq.shape[1]
        ans = [b[1] for b in bl]; A = len(ans)
        an_t = torch.tensor(ans, device="cuda")[None]
        idx = torch.arange(off, off + A); off += A
        z0 = torch.stack([b[2] for b in bl]).view(1, -1, ED)
        z1 = EPS1[idx].cuda().view(1, -1, ED)
        cache, hfin = no.clean_pass(model, seq)
        hc = hfin[0, an_t[0] - 1][None]
        PT = no.student_logits(z0, an_t, cache, T, no.TEACHER).float().softmax(-1).view(A, BLOCK, -1)
        ti = (an_t[0, :, None] + torch.arange(BLOCK, device="cuda") - 1).reshape(-1)
        PAR = model.ar_head(hfin[0, ti]).float().softmax(-1).view(A, BLOCK, -1)
        zp0, _ = apply(z0, hc); zp1, _ = apply(z1, hc)
        lq0 = no.student_logits(zp0, an_t, cache, T)
        lq1 = no.student_logits(zp1, an_t, cache, T)
        m = no.metrics(lq0, PT, PAR, zp0.view(A, BLOCK, ED), z0.view(A, BLOCK, ED), ids, ans, no.U[idx])
        m["sens"] = (0.5 * (lq0.float().softmax(-1) - lq1.float().softmax(-1)).abs().sum(-1)).view(A, BLOCK).mean(-1)
        for k in ("tvT_w", "tvR_w", "tvR", "top1T", "exp_al", "mc_al", "ent", "maxp", "z_norm", "dz_rel", "sens"):
            acc.setdefault(k, []).append(m[k].cpu())
    acc = {k: torch.cat(v) for k, v in acc.items()}
    torch.save(acc, os.path.join(OUT, f"eval-{step}.pt"))
    x = acc["mc_al"]
    rec = {"step": step, "mc_hm": (1 / (1 / x).mean()).item(), "mc_am": x.mean().item(),
           **{k: v.mean().item() for k, v in acc.items() if k != "mc_al"}}
    with open(os.path.join(OUT, "eval.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("EVAL " + json.dumps({k: round(v, 4) for k, v in rec.items()}), flush=True)
    net.train()


rng = random.Random(int(cfg["seed"]))
t0, agg = time.time(), []
evaluate(0)
for step in range(1, STEPS + 1):
    lr = LR * min(1.0, step / int(cfg["warmup"]))
    for pg in opt.param_groups:
        pg["lr"] = lr
    agg.append(train_step(step, rng))
    if step % 50 == 0:
        rec = {"step": step, **{k: sum(x[k] for x in agg) / len(agg) for k in agg[0]}, "s_per_step": (time.time() - t0) / 50}
        with open(os.path.join(OUT, "train.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        if step % 500 == 0:
            print(json.dumps({k: round(v, 4) for k, v in rec.items()}), flush=True)
        agg, t0 = [], time.time()
    if step % EV == 0 or step == STEPS:
        torch.save({"net": net.state_dict(), "cfg": cfg, "step": step}, os.path.join(OUT, "phi.pt"))
        evaluate(step)
        t0 = time.time()
