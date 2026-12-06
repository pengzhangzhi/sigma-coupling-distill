"""Train a DFlash2-style causal candidate-selection head on a FROZEN coupling-distilled 5-layer drafter.

Loss: teacher-forced CE over the head's K candidates on Sigma's own T=1 samples (on-policy WildChat rows), predecessor
= gold previous token, slot k weighted by exp(-k/7) (same position decay / data / batch / anchors as the CD runs).
Slots whose target is not among the K candidates cannot be produced by the head and are masked (coverage is logged).
Only the head trains; Sigma, the backbone layers, noise projection and diffusion head are frozen. No auxiliary losses.

  python causal_head/train_head.py --run cd5-causalhead --backbone data/cd5_tv_60k.pt
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from head import CandidateSelector  # noqa: E402
from scd.data import load_rows, pad_batch, sample_anchors  # noqa: E402
from scd.distill import slot_weights  # noqa: E402
from scd.metrics import expected_al  # noqa: E402
from scd.sigma import BLOCK, ED, DraftConsts, clean_pass, load_sigma, packed_mask, packed_positions, run_layers  # noqa: E402
from scd.student import load_student  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--backbone", default="data/cd5_tv_60k.pt")
p.add_argument("--top_k", type=int, default=16)
p.add_argument("--rank", type=int, default=256)
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--anchors", type=int, default=16)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--decay_gamma", type=float, default=7.0)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--train_data", default="onpolicy_train_25k.pt,onpolicy_train_25k_b.pt")
p.add_argument("--held_data", default="onpolicy_heldout.pt")
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--eval_anchors", type=int, default=32)
p.add_argument("--keep_every", type=int, default=2500)
p.add_argument("--save_every", type=int, default=500)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_steps_this_job", type=int, default=0)
p.add_argument("--runs_dir", default=os.environ.get("SCD_RUNS", "runs"))
a = p.parse_args()

OUT = os.path.join(a.runs_dir, a.run)
os.makedirs(OUT, exist_ok=True)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.matmul.allow_tf32 = True
tok, model = load_sigma()
dc = DraftConsts(model)
backbone, bck = load_student(model, a.backbone)  # bf16, frozen
train_rows = [r for r in load_rows(a.train_data) if r[0].numel() - r[1] >= 3 * a.anchors]
held_rows = load_rows(a.held_data)
CFG = {"top_k": a.top_k, "rank": a.rank, "backbone": a.backbone, "backbone_step": bck["step"], "layers": bck["layers"]}
head = CandidateSelector(model.config.vocab_size, model.config.hidden_size, a.rank, a.top_k).cuda()
ema = CandidateSelector(model.config.vocab_size, model.config.hidden_size, a.rank, a.top_k).cuda().requires_grad_(False)
ema.load_state_dict(head.state_dict())
params = list(head.parameters())
NPARAM = sum(x.numel() for x in params)
print(f"train rows {len(train_rows)} | held rows {len(held_rows)} | backbone {a.backbone} step {bck['step']} "
      f"layers {bck['layers']} | head params {NPARAM / 1e6:.2f}M (K={a.top_k}, rank={a.rank})", flush=True)
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)


def lr_at(s):
    if s < a.warmup:
        return a.lr * s / a.warmup
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))


@torch.no_grad()
def backbone_block(ids, anchors, z):
    """Frozen backbone on packed blocks -> (normed hidden [B,N,H] bf16, logits [B,N,V] fp32, positions [B,N])."""
    T = ids.shape[1]
    cache, hfin = clean_pass(model, ids)
    pos = packed_positions(anchors)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h, _ = run_layers(model, backbone.layers, dc.inputs(z), pos, packed_mask(anchors, T), cache)
        hn = backbone.norm(h)
    return hn, dc.logits(hn, z), pos, hfin


def head_terms(hd, hn, lg, ids, pos, lens):
    """Teacher-forced head scores and targets. Returns scores [B,N,K], unary [B,N,K], cand, in-set onehot, valid mask."""
    T = ids.shape[1]
    tgt = ids.gather(1, pos.clamp(max=T - 1))
    pred = ids.gather(1, (pos - 1).clamp(0, T - 1))
    valid = pos < lens[:, None]
    unary, cand = hd.candidates(lg)
    onehot = cand == tgt[..., None]
    scores = hd.pair_scores(hn, unary, cand, pred)
    return scores, unary, cand, onehot, valid, tgt


def cand_ce(scores, onehot):
    return torch.logsumexp(scores, -1) - (scores * onehot).sum(-1)


@torch.no_grad()
def run_eval(step):
    """Held-out on-policy rows, identical anchors/z every time: candidate coverage, head CE, teacher-forced expected AL
    of backbone (full softmax), top-K truncated backbone and head (q_j given the gold predecessor)."""
    gen = torch.Generator().manual_seed(1234)
    anchors = sample_anchors(held_rows, a.eval_anchors, gen, need_full_block=True)
    zgen = torch.Generator(device="cuda").manual_seed(1235)
    acc = {k: [] for k in ["cov", "pmass", "ce_head", "ce_unary", "tv_bb", "tv_trunc", "tv_head", "top1_head"]}
    for (ids, _), an in zip(held_rows, anchors):
        if an is None:
            continue
        seq = ids[None].cuda()
        for s in range(0, an.numel(), 16):
            anc = an[s:s + 16][None].cuda()
            z = torch.randn(1, anc.shape[1] * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zgen)
            hn, lg, pos, hfin = backbone_block(seq, anc, z)
            scores, unary, cand, onehot, valid, tgt = head_terms(ema, hn, lg, seq, pos, torch.tensor([seq.shape[1]], device="cuda"))
            lp = model.ar_head(hfin[0, pos[0] - 1]).float().softmax(-1)  # target p at each slot [N,V]
            pk = lp.gather(1, cand[0])  # p on candidates [N,K]
            qh = scores[0].softmax(-1)
            qt = unary[0].softmax(-1)
            A = anc.shape[1]
            tv_head = 1 - torch.minimum(pk, qh).sum(-1)  # q is 0 outside candidates
            tv_trunc = 1 - torch.minimum(pk, qt).sum(-1)
            tv_bb = 0.5 * (lg[0].softmax(-1) - lp).abs().sum(-1)
            cov = onehot[0].any(-1)
            acc["cov"].append(cov.float()); acc["pmass"].append(pk.sum(-1))
            acc["ce_head"].append(cand_ce(scores[0], onehot[0])[cov]); acc["ce_unary"].append(cand_ce(unary[0], onehot[0])[cov])
            acc["top1_head"].append((cand[0].gather(1, qh.argmax(-1, keepdim=True))[:, 0] == tgt[0]).float())
            for k, v in [("tv_bb", tv_bb), ("tv_trunc", tv_trunc), ("tv_head", tv_head)]:
                acc[k].append(v.view(A, BLOCK))
    res = {"step": step}
    for k in ["cov", "pmass", "ce_head", "ce_unary", "top1_head"]:
        res[k] = torch.cat(acc[k]).mean().item()
    for k in ["tv_bb", "tv_trunc", "tv_head"]:
        tv = torch.cat(acc[k])
        res[k] = tv.mean().item()
        res["exp_al_" + k[3:]] = expected_al(tv).mean().item()
    with open(os.path.join(OUT, "eval.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}), flush=True)


def save(step):
    ck = {"head": head.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": CFG}
    torch.save(ck, os.path.join(OUT, "latest.pt.tmp"))
    os.replace(os.path.join(OUT, "latest.pt.tmp"), os.path.join(OUT, "latest.pt"))
    if step % a.keep_every == 0 or step == a.steps:
        torch.save({"ema": ema.state_dict(), "step": step, "cfg": CFG}, os.path.join(OUT, f"head-{step}.pt"))


step = 0
lp_ = os.path.join(OUT, "latest.pt")
if os.path.exists(lp_):
    ck = torch.load(lp_, map_location="cuda", weights_only=True)
    head.load_state_dict(ck["head"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
    print(f"resumed at step {step}", flush=True)
json.dump({**vars(a), **CFG, "head_params": NPARAM}, open(os.path.join(OUT, "config.json"), "w"), indent=1)
W = slot_weights(a.decay_gamma)
if step == 0:
    run_eval(0)
    save(0)
rng = random.Random(a.seed)
for _ in range(step):
    rng.sample(range(len(train_rows)), a.bs)
agg, n_agg, t_last, start = None, 0, time.time(), step
while step < a.steps:
    batch = [train_rows[i] for i in rng.sample(range(len(train_rows)), a.bs)]
    g = torch.Generator().manual_seed(a.seed * 1000003 + step)
    anchors = torch.stack(sample_anchors(batch, a.anchors, g, need_full_block=False)).cuda()
    ids = pad_batch([r[0] for r in batch])
    lens = torch.tensor([r[0].numel() for r in batch], device="cuda")
    zg = torch.Generator(device="cuda").manual_seed(a.seed * 1000003 + step + 7)
    z = torch.randn(a.bs, a.anchors * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zg)
    hn, lg, pos, _ = backbone_block(ids, anchors, z)
    for pg in opt.param_groups:
        pg["lr"] = lr_at(step)
    opt.zero_grad(set_to_none=True)
    scores, unary, cand, onehot, valid, _ = head_terms(head, hn, lg, ids, pos, lens)
    cov = onehot.any(-1)
    w = W.repeat(a.anchors)[None] * (valid & cov)
    ce = cand_ce(scores, onehot)
    loss = (ce * w).sum() / w.sum()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
    opt.step()
    with torch.no_grad():
        for pe, ps in zip(ema.parameters(), head.parameters()):
            pe.lerp_(ps, 1 - a.ema)
        ce_u = (cand_ce(unary, onehot) * w).sum() / w.sum()
        cv = (cov & valid).sum() / valid.sum()
    step += 1
    st = torch.stack([loss.detach(), ce_u, cv, gn.float()])
    agg, n_agg = (st if agg is None else agg + st), n_agg + 1
    if step % 50 == 0:
        v = (agg / n_agg).tolist()
        print(json.dumps({"step": step, "loss": round(v[0], 5), "ce_unary": round(v[1], 5), "coverage": round(v[2], 4),
                          "grad_norm": round(v[3], 4), "lr": lr_at(step - 1),
                          "step_time_s": round((time.time() - t_last) / n_agg, 4)}), flush=True)
        agg, n_agg, t_last = None, 0, time.time()
    if step % a.eval_every == 0 or step == a.steps:
        run_eval(step)
    if step % a.save_every == 0 or step == a.steps:
        save(step)
    if a.max_steps_this_job and step - start >= a.max_steps_this_job:
        break
print("done", flush=True)
