"""FlashMap training on Sigma, both stages (mirrors scripts/train.py for data, batching, seeding and resumability).

  # stage 1: the flow teacher (60k steps, AdamW(0.9,0.95) wd 0.1 on matrices, lr 6e-4 cosine, 4% warmup)
  torchrun --nproc_per_node 2 baselines/flashmap/train.py --stage flow --run bl-flashmap-teacher
  # stage 2: flow-map distillation on top (36k steps = 60k * 12/20 epochs of the official recipe; lr 5e-5 WSD, no wd)
  torchrun --nproc_per_node 2 baselines/flashmap/train.py --stage map --run bl-flashmap-distill \
      --teacher $SCD_RUNS/bl-flashmap-teacher/step-60000.pt

Global batch: 8 rows / step (split over GPUs), 16 anchors x 32 slots per row, rows / anchors seeded by step exactly as
scripts/train.py. Target features (Sigma layers [1,6,12,18,23] outputs) are computed online by a frozen bf16 Sigma
clean pass. Writes runs/<run>/: latest.pt (resume), step-<k>.pt (every --keep_every; loadable by drafter.build),
train.jsonl. Re-running the same command resumes. No EMA (the official recipe has none).
"""
import argparse
import datetime
import json
import math
import os
import random
import sys
import time

import torch
import torch.distributed as dist

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from baselines.common.loop import FeatureTap  # noqa: E402
from baselines.flashmap.model import FlashMapDraftModel, FlashMapObjective, build_labels, default_config, map_from_flow  # noqa: E402
from scd.data import load_rows, pad_batch, sample_anchors  # noqa: E402
from scd.sigma import BLOCK, clean_pass, load_sigma  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--stage", choices=["flow", "map"], required=True)
p.add_argument("--teacher", default="", help="stage map: the stage-1 flow checkpoint (step-*.pt)")
p.add_argument("--steps", type=int, default=0, help="default: 60000 (flow), 36000 (map)")
p.add_argument("--bs", type=int, default=8)
p.add_argument("--anchors", type=int, default=16)
p.add_argument("--lr", type=float, default=0.0, help="default: 6e-4 (flow), 5e-5 (map)")
p.add_argument("--wd", type=float, default=-1.0, help="default: 0.1 (flow), 0 (map); matrices only")
p.add_argument("--warmup_ratio", type=float, default=0.04)
p.add_argument("--decay_ratio", type=float, default=0.2, help="map (wsd): cosine anneal over the last 20%%")
p.add_argument("--gamma", type=float, default=7.0, help="slot weight exp(-k/gamma), k=0 the first drafted token")
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--chunk_blocks", type=int, default=128, help="official objective_chunk_blocks (checkpointed LM-head chunks)")
p.add_argument("--train_data", default="onpolicy_train_25k.pt,onpolicy_train_25k_b.pt")
p.add_argument("--save_every", type=int, default=500)
p.add_argument("--keep_every", type=int, default=10000)
p.add_argument("--log_every", type=int, default=10)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_steps_this_job", type=int, default=0)
p.add_argument("--measure_flops", default="", help="write FLOPs of one full global-batch step (1 GPU) to this json and exit")
p.add_argument("--runs_dir", default=os.environ.get("SCD_RUNS", "runs"))
a = p.parse_args()
FLOW = a.stage == "flow"
a.steps = a.steps or (60000 if FLOW else 36000)
a.lr = a.lr or (6e-4 if FLOW else 5e-5)
a.wd = a.wd if a.wd >= 0 else (0.1 if FLOW else 0.0)

WORLD, RANK = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
if WORLD > 1:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
assert a.bs % WORLD == 0
LB, MAIN = a.bs // WORLD, RANK == 0


def log(*x):
    if MAIN:
        print(*x, flush=True)


OUT = os.path.join(a.runs_dir, a.run)
os.makedirs(OUT, exist_ok=True)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.matmul.allow_tf32 = True

tok, sigma = load_sigma()
train_rows = [r for r in load_rows(a.train_data) if r[0].numel() - r[1] >= 3 * a.anchors]

# ---- model: stage 1 fresh (official init); stage 2 = map initialized from the frozen flow
if FLOW:
    draft = FlashMapDraftModel(default_config(flow_map=False)).cuda().float()
    flow = None
else:
    assert a.teacher, "--teacher required for --stage map"
    tck = torch.load(a.teacher, map_location="cuda", weights_only=False)
    flow = FlashMapDraftModel(tck["config"]).cuda()
    flow.load_state_dict(tck["model"])
    draft = map_from_flow(flow).float()
    flow = flow.to(torch.bfloat16)  # official: the frozen teacher runs in the training compute dtype
LAYERS = draft.target_layer_ids
obj = FlashMapObjective(draft, sigma.encoder.embed_tokens, sigma.ar_head, stage=a.stage, flow=flow, gamma=a.gamma,
                        chunk_blocks=a.chunk_blocks)
params = [x for x in draft.parameters() if x.requires_grad]
groups = [{"params": [x for x in params if x.ndim >= 2], "weight_decay": a.wd},
          {"params": [x for x in params if x.ndim < 2], "weight_decay": 0.0}]
opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95))
WARM = int(a.warmup_ratio * a.steps)


def lr_at(s):
    """Official CosineAnnealingWarmupLR (flow, to 0) / StableDecayWarmupLR (map): linear warmup (s+1)/W."""
    if s < WARM:
        return a.lr * (s + 1) / WARM
    k = s - WARM
    if FLOW:
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(k, a.steps - WARM) / (a.steps - WARM)))
    decay = max(1, int(a.decay_ratio * a.steps))
    stable = max(0, a.steps - WARM - decay)
    return a.lr if k < stable else a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (k - stable) / decay)))


step = 0
latest = os.path.join(OUT, "latest.pt")
if os.path.exists(latest):
    ck = torch.load(latest, map_location="cuda", weights_only=False)
    draft.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
    log(f"resumed {latest} at step {step}")
n_train = sum(x.numel() for x in params)
log(json.dumps({"stage": a.stage, "rows": len(train_rows), "gpus": WORLD, "layers": LAYERS, "trainable_params": n_train,
                "steps": a.steps, "lr": a.lr, "wd": a.wd, "warmup": WARM}))
if MAIN:
    json.dump({**vars(a), "layers": LAYERS, "trainable_params": n_train, "world": WORLD, "config": draft.config},
              open(os.path.join(OUT, "args.json"), "w"), indent=1)


def save(step):
    ck = {"model": draft.state_dict(), "opt": opt.state_dict(), "step": step, "config": draft.config, "stage": a.stage}
    torch.save(ck, latest + ".tmp")
    os.replace(latest + ".tmp", latest)
    if step % a.keep_every == 0 or step == a.steps:
        torch.save({"model": draft.state_dict(), "step": step, "config": draft.config, "stage": a.stage,
                    "teacher": a.teacher or None}, os.path.join(OUT, f"step-{step}.pt"))


def global_batch(rng, step):
    batch = [train_rows[i] for i in rng.sample(range(len(train_rows)), a.bs)]
    g = torch.Generator().manual_seed(a.seed * 1000003 + step)
    first = torch.stack(sample_anchors(batch, a.anchors, g, need_full_block=False)).cuda()
    ids = pad_batch([r[0] for r in batch])
    lens = torch.tensor([r[0].numel() for r in batch], device="cuda")
    return ids, lens, first


_warned = []


def allreduce_grads(bucket=16):
    if WORLD == 1:
        return
    for x in params:  # a parameter outside this rank's graph: zero grad, so every rank all-reduces the same tensors
        if x.grad is None:
            if not _warned:
                _warned.append(1)
                print("WARNING", f"[rank {RANK}] params without grad (zero-filled): {[n for n, q in draft.named_parameters() if q.grad is None]}", flush=True)
            x.grad = torch.zeros_like(x)
    grads = [x.grad for x in params]
    for i in range(0, len(grads), bucket):
        chunk = grads[i:i + bucket]
        flat = torch.cat([g.reshape(-1) for g in chunk])
        dist.all_reduce(flat, op=dist.ReduceOp.AVG)
        o = 0
        for g in chunk:
            g.copy_(flat[o:o + g.numel()].view_as(g))
            o += g.numel()


def train_step(step, ids, lens, first):
    """One optimizer step on this rank's slice. Randomness: map times drawn for the GLOBAL batch (identical on every
    rank, then sliced) so the antithetic stratification and exact category counts cover all 128 blocks; flow times and
    noise from a per-(step, rank) generator."""
    sl = slice(RANK * LB, (RANK + 1) * LB)
    gen = torch.Generator(device="cuda").manual_seed((a.seed * 1000003 + step) * 64 + 7 + RANK)
    anchors, tgt, mask = build_labels(ids, lens, first, BLOCK)
    times = None
    if not FLOW:
        gg = torch.Generator(device="cuda").manual_seed((a.seed * 1000003 + step) * 64 + 5)
        times = tuple(x[sl] for x in obj.sample_map_times(tuple(anchors.shape), ids.device, gg))
    ids_l = ids[sl]
    with torch.no_grad():
        tap = FeatureTap(sigma, LAYERS)
        try:
            clean_pass(sigma, ids_l)
            feats = tap.pop()
        finally:
            tap.close()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        num, den, met = obj(ids_l, feats, anchors[sl], tgt[sl], mask[sl], gen=gen, times=times)
    loss = num / den.clamp_min(1e-6)
    loss.backward()
    return loss.detach(), met


if a.measure_flops:
    from torch.utils.flop_counter import FlopCounterMode
    assert WORLD == 1
    rng = random.Random(a.seed)
    ids, lens, first = global_batch(rng, 0)
    opt.zero_grad(set_to_none=True)
    train_step(0, ids, lens, first)  # warm-up
    opt.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False) as fc:
        train_step(0, ids, lens, first)
    tot = fc.get_total_flops()
    by_mod = {k: v for k, v in fc.get_flop_counts().items() if k in ("Global",)}
    torch.cuda.synchronize(); t0 = time.time()
    for i in range(3):
        opt.zero_grad(set_to_none=True); train_step(i, ids, lens, first)
        torch.nn.utils.clip_grad_norm_(params, a.clip); opt.step()
    torch.cuda.synchronize()
    with torch.no_grad():  # the frozen Sigma clean pass alone (fwd), for the breakdown
        with FlopCounterMode(display=False) as fs:
            clean_pass(sigma, ids)
    n_frozen = sum(x.numel() for x in draft.parameters() if not x.requires_grad)
    n_teacher = 0 if flow is None else sum(x.numel() for x in flow.parameters())
    rec = {"stage": a.stage, "flops_per_step": tot, "flops_sigma_fwd": fs.get_total_flops(),
           "flops_drafter_fwd_bwd": tot - fs.get_total_flops(), "rows_per_step": a.bs, "blocks_per_step": a.bs * a.anchors,
           "trainable_params": n_train, "frozen_params_in_module": n_frozen, "frozen_teacher_params": n_teacher,
           "borrowed_target_params": sigma.encoder.embed_tokens.weight.numel() + sigma.ar_head.weight.numel(),
           "step_time_s_1gpu_full_batch": (time.time() - t0) / 3, "max_mem_gb_1gpu_full_batch": torch.cuda.max_memory_allocated() / 2 ** 30}
    print(json.dumps(rec, indent=1))
    json.dump(rec, open(a.measure_flops, "w"), indent=1)
    sys.exit(0)
if WORLD > 1:
    dist.barrier()
rng = random.Random(a.seed)
for _ in range(step):  # replay the data order on resume
    rng.sample(range(len(train_rows)), a.bs)
agg, n_agg, t_last, start = None, 0, time.time(), step
draft.train()
while step < a.steps:
    ids, lens, first = global_batch(rng, step)
    for pg in opt.param_groups:
        pg["lr"] = lr_at(step)
    opt.zero_grad(set_to_none=True)
    loss, met = train_step(step, ids, lens, first)
    allreduce_grads()
    gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
    opt.step()
    step += 1
    acc = met["acc"][0] / met["acc"][1].clamp_min(1)
    st = [loss, acc.reshape(()), gn.float()]
    if not FLOW:
        st.append((met["kl"][0] / met["kl"][1].clamp_min(1e-6)).reshape(()))
        gkl, gden = met["kl_groups"]; gcor, gcnt = met["acc_groups"]
        st += list(gkl / gden.clamp_min(1e-6)) + list(gcor / gcnt.clamp_min(1))
    st = torch.stack([x.float().reshape(()) for x in st])
    agg, n_agg = (st if agg is None else agg + st), n_agg + 1
    if step % a.log_every == 0:
        if WORLD > 1:
            dist.all_reduce(agg, op=dist.ReduceOp.AVG)
        v = (agg / n_agg).tolist()
        names = ["loss", "acc", "grad_norm"] + ([] if FLOW else ["kl", "kl_diag", "kl_off", "kl_boundary", "acc_diag",
                                                                  "acc_off", "acc_boundary"])
        rec = {"step": step, **{k: round(x, 6) for k, x in zip(names, v)}, "lr": lr_at(step - 1),
               "step_time_s": round((time.time() - t_last) / n_agg, 4),
               "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
        log(json.dumps(rec))
        if MAIN:
            with open(os.path.join(OUT, "train.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        agg, n_agg, t_last = None, 0, time.time()
    if MAIN and (step % a.save_every == 0 or step == a.steps):
        save(step)
    if WORLD > 1 and step % a.save_every == 0:
        dist.barrier()
    if a.max_steps_this_job and step - start >= a.max_steps_this_job:
        if MAIN:
            save(step)
        break
if WORLD > 1:
    dist.destroy_process_group()
log("done")
