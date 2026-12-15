"""EXP-003 v2: learn a one-step noise policy z' = z + f(z, c) in front of a FROZEN CD5 (or, as the matched-budget
baseline, fine-tune CD5's weights directly on the same loss with no policy).

Loss: position-weighted (gamma 7) full-vocab TV between CD5(z', prefix) and Sigma's AR head teacher-forced on the
offline continuation, backpropagated through the frozen drafter (incl. the analytic z-prior term of the head) into f.
Same data order, anchors and noise for every configuration (seeded by step). AdamW (0.9, 0.95), clip 1, linear
warmup then constant, EMA 0.999. Evaluated (EMA and raw weights) on the EXP-001/002 held-out 512 blocks with their
z0 and MC-AL uniforms, so step 0 is the EXP-002 z0 row. Resumable (state every 1000 steps).

  python noise_policy/train_policy.py --arch tf --lr 3e-4 --run tf_lr3e-4
  python noise_policy/train_policy.py --arch finetune --lr 3e-5 --wd 0 --run ft_lr3e-5
"""
import argparse
import json
import os
import random
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--arch", choices=["ctx_mlp", "ctxz_mlp", "tf", "finetune"], required=True)
p.add_argument("--run", required=True)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--wd", type=float, default=0.01)
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--evals", default="0,1000,2000,5000,10000,20000")
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--anchors", type=int, default=16)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_rows", type=int, default=0, help="smoke: eval on the first N held-out rows only")
p.add_argument("--out_root", default="/work/zp70/sigma_cd/results/noise_policy")
a = p.parse_args()
sys.argv = [sys.argv[0], "--target", "ar"] + (["--max_rows", str(a.max_rows)] if a.max_rows else [])
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "noise_opt"))
sys.path.insert(0, HERE)
import torch  # noqa: E402
import noise_opt as no  # noqa: E402  (frozen Sigma + CD5, the 512 held-out blocks, metrics)
from policy import apply_policy, make_policy  # noqa: E402
from scd.student import student_from_teacher  # noqa: E402

BLOCK, ED, model, dc, st, W = no.BLOCK, no.ED, no.model, no.dc, no.st, no.W
HDIM = model.encoder.norm.weight.shape[0]
EVALS = sorted({int(x) for x in a.evals.split(",")} | {0, a.steps})
OUT = os.path.join(a.out_root, a.run)
os.makedirs(OUT, exist_ok=True)
json.dump(vars(a), open(os.path.join(OUT, "cfg.json"), "w"))
torch.manual_seed(a.seed)
FT = a.arch == "finetune"

if FT:  # trainable fp32 copy of CD5 (+ EMA); the frozen bf16 CD5 `st` is untouched
    net = student_from_teacher(model, st.layer_ids).cuda().float()
    net.load_state_dict({k: v.float() for k, v in st.state_dict().items()})
else:
    net = make_policy(a.arch, HDIM).cuda()
ema = [x.detach().clone() for x in net.parameters()]
params = [x for x in net.parameters() if x.requires_grad]
n_params = sum(x.numel() for x in params)
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)
train_rows = [r for r in no.load_rows("onpolicy_train_25k.pt,onpolicy_train_25k_b.pt") if r[0].numel() - r[1] >= BLOCK + a.anchors]
print(f"EXP-003v2 arch={a.arch} lr={a.lr} wd={a.wd} | trainable params {n_params:,} | train rows {len(train_rows)} | "
      f"bs {a.bs} rows x {a.anchors} blocks | steps {a.steps}", flush=True)


def drafter(weights="raw"):
    """-> (layers, norm) of the drafter and the policy to use (None for the finetune baseline)."""
    m = net
    if weights == "ema":
        m = EMA_NET
    return ((m.layers, m.norm), None) if FT else ((st.layers, st.norm), m)


EMA_NET = student_from_teacher(model, st.layer_ids).cuda().float() if FT else make_policy(a.arch, HDIM).cuda()
EMA_NET.requires_grad_(False)


def sync_ema_net():
    with torch.no_grad():
        for d_, s_ in zip(EMA_NET.parameters(), ema):
            d_.copy_(s_)


def train_step(step, rng):
    batch = [train_rows[j] for j in rng.sample(range(len(train_rows)), a.bs)]
    anchors = torch.stack(no.sample_anchors(batch, a.anchors, torch.Generator().manual_seed(10_000 + step), need_full_block=True)).cuda()
    ids = no.pad_batch([r[0] for r in batch])
    B, T = ids.shape
    zg = torch.Generator(device="cuda").manual_seed(1_000_000 + step)  # fresh training noise, disjoint from eval seeds
    z = torch.randn(B, a.anchors * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zg)
    with torch.no_grad():
        cache, hfin = no.clean_pass(model, ids)
        c = hfin.gather(1, (anchors - 1)[..., None].expand(-1, -1, HDIM))  # last token BEFORE each block
        pos = (anchors[..., None] + torch.arange(BLOCK, device="cuda") - 1).reshape(B, -1)
        P = model.ar_head(hfin.gather(1, pos[..., None].expand(-1, -1, HDIM))).float().softmax(-1)
    if FT:
        zp, dn = z, torch.zeros(1)
        layers, norm = net.layers, net.norm
    else:
        zp, dn = apply_policy(net, z, c)
        layers, norm = st.layers, st.norm
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lq = no.draft_logits(model, dc, layers, norm, zp, anchors, cache, T)
    tv = 0.5 * (lq.float().softmax(-1) - P).abs().sum(-1).view(B, a.anchors, BLOCK)
    loss = ((tv * W).sum(-1) / W.sum()).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    with torch.no_grad():
        for e_, p_ in zip(ema, net.parameters()):
            e_.lerp_(p_.detach(), 1 - a.ema)
    return {"loss": loss.item(), "tv": tv.mean().item(), "disp": dn.mean().item(), "gn": gn.item()}


GIDX = {b[3]: i for i, b in enumerate(no.blocks)}  # block -> index into U / EPS1 (global selected-block order)
EPS1 = torch.randn(len(no.blocks), BLOCK, ED, generator=torch.Generator().manual_seed(99), dtype=torch.float64)


@torch.no_grad()
def evaluate(step, which):
    (layers, norm), pol = drafter(which)
    acc, off = {}, 0
    for r in no.row_ids:
        bl = no.by_row[r]
        ids, _ = no.rows[r]
        seq = ids[None].cuda(); T = seq.shape[1]
        ans = [b[1] for b in bl]; A = len(ans)
        an_t = torch.tensor(ans, device="cuda")[None]
        idx = torch.tensor([GIDX[b[3]] for b in bl]); off += A
        z0 = torch.stack([b[2] for b in bl]).view(1, -1, ED)
        z1 = EPS1[idx].cuda().view(1, -1, ED)
        cache, hfin = no.clean_pass(model, seq)
        c = hfin[0, an_t[0] - 1][None]
        PT = no.student_logits(z0, an_t, cache, T, no.TEACHER).float().softmax(-1).view(A, BLOCK, -1)
        ti = (an_t[0, :, None] + torch.arange(BLOCK, device="cuda") - 1).reshape(-1)
        PAR = model.ar_head(hfin[0, ti]).float().softmax(-1).view(A, BLOCK, -1)
        zp0, d0 = (z0, torch.zeros(A)) if pol is None else apply_policy(pol, z0, c)
        zp1, _ = (z1, None) if pol is None else apply_policy(pol, z1, c)
        lq0 = no.student_logits(zp0, an_t, cache, T, (layers, norm))
        lq1 = no.student_logits(zp1, an_t, cache, T, (layers, norm))
        m = no.metrics(lq0, PT, PAR, zp0.view(A, BLOCK, ED), z0.view(A, BLOCK, ED), ids, ans, no.U[idx])
        m["sens"] = (0.5 * (lq0.float().softmax(-1) - lq1.float().softmax(-1)).abs().sum(-1)).view(A, BLOCK).mean(-1)
        m["f_norm"] = d0.float()
        for k in ("tvT_w", "tvT", "tvR_w", "tvR", "top1T", "exp_al", "mc_al", "mc_acc1", "ent", "maxp", "z_norm", "dz_rel", "sens", "f_norm"):
            acc.setdefault(k, []).append(m[k].cpu())
    acc = {k: torch.cat(v) for k, v in acc.items()}
    torch.save(acc, os.path.join(OUT, f"eval-{which}-{step}.pt"))
    x = acc["mc_al"]
    rec = {"step": step, "w": which, "mc_hm": (1 / (1 / x).mean()).item(), "mc_am": x.mean().item(),
           **{k: v.mean().item() for k, v in acc.items() if k != "mc_al"}}
    with open(os.path.join(OUT, "eval.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("EVAL " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)


STATE = os.path.join(OUT, "state.pt")
step, rng, gpu_s = 0, random.Random(a.seed), 0.0
if os.path.exists(STATE):
    s_ = torch.load(STATE, weights_only=False)
    net.load_state_dict(s_["net"]); opt.load_state_dict(s_["opt"]); ema = [e.cuda() for e in s_["ema"]]
    step, gpu_s = s_["step"], s_["gpu_s"]; rng.setstate(s_["rng"])
    print(f"resumed at step {step}", flush=True)
else:
    for f_ in ("eval.jsonl", "train.jsonl"):
        if os.path.exists(os.path.join(OUT, f_)):
            os.remove(os.path.join(OUT, f_))
    sync_ema_net()
    net.eval(); evaluate(0, "raw"); net.train()


def save_state():
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "ema": ema, "step": step, "gpu_s": gpu_s,
                "rng": rng.getstate()}, STATE + ".tmp")
    os.replace(STATE + ".tmp", STATE)


agg, t0 = [], time.time()
while step < a.steps:
    step += 1
    for pg in opt.param_groups:
        pg["lr"] = a.lr * min(1.0, step / a.warmup)
    ts = time.time()
    agg.append(train_step(step, rng))
    torch.cuda.synchronize(); gpu_s += time.time() - ts
    if step % 50 == 0:
        rec = {"step": step, **{k: sum(x[k] for x in agg) / len(agg) for k in agg[0]}, "s_per_step": (time.time() - t0) / 50,
               "train_gpu_h": gpu_s / 3600}
        with open(os.path.join(OUT, "train.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        if step % 500 == 0:
            print(json.dumps({k: round(v, 4) for k, v in rec.items()}), flush=True)
        agg, t0 = [], time.time()
    if step in EVALS:
        sync_ema_net()
        torch.save({"ema": EMA_NET.state_dict(), "raw": net.state_dict(), "arch": a.arch, "step": step, "cfg": vars(a),
                    "n_params": n_params, "layers": st.layer_ids}, os.path.join(OUT, f"ckpt-{step}.pt"))
        net.eval()
        evaluate(step, "ema"); evaluate(step, "raw")
        net.train()
        t0 = time.time()
    if step % 1000 == 0 or step == a.steps:
        save_state()
json.dump({"done": True, "train_gpu_h": gpu_s / 3600, "n_params": n_params}, open(os.path.join(OUT, "done.json"), "w"))
print("done", flush=True)
