"""Batch-size-1 latency of the noise policies (H200): policy forward alone, and the full draft call (policy + CD5) vs
CD5 alone, on a real prefix (first eval prompt, ~prompt length) with CUDA events, median of 500 calls after warm-up.
  python noise_policy/bench_latency.py OUT.json [ckpt.pt ...]   (no ckpt: zero-init policies; latency is weight-free)
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import torch  # noqa: E402
from policy import BLOCK, ED, make_policy, policy_draft_fn  # noqa: E402
from scd.data import eval_prompts  # noqa: E402
from scd.sigma import DraftConsts, load_sigma, new_cache  # noqa: E402
from scd.spec import make_draft_fn  # noqa: E402
from scd.student import load_student  # noqa: E402

torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma()
dc = DraftConsts(model)
st, _ = load_student(model, os.path.join(os.environ.get("SCD_DATA", "data"), "cd5_tv_60k.pt"))
H = model.encoder.norm.weight.shape[0]
pr = eval_prompts(tok, 1)[0].cuda()[None]
P = pr.shape[1]
cache = new_cache(model)
kv = torch.ones(1, P, dtype=torch.bool, device="cuda")
with torch.no_grad():
    h = model._encode_clean(pr, 0, torch.arange(P, device="cuda")[None], kv, cache)
c = h[:, -1]
bpos = (P + torch.arange(BLOCK, device="cuda"))[None]
z = torch.randn(1, BLOCK, ED, device="cuda", dtype=torch.float64)


@torch.no_grad()
def timeit(fn, n=500):
    for _ in range(50):
        fn()
    ts = []
    for _ in range(n):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


pols = {a_: make_policy(a_, H).cuda().eval() for a_ in ("ctx_mlp", "ctxz_mlp", "tf")}
for ckp in sys.argv[2:]:
    ck = torch.load(ckp, map_location="cuda", weights_only=False)
    pols[ck["arch"]].load_state_dict(ck["ema"])
base = make_draft_fn(model, dc, st)
sig = make_draft_fn(model, dc)
res = {"gpu": torch.cuda.get_device_name(0), "prefix_len": P,
       "cd5_draft_ms": timeit(lambda: base(z, cache, kv, bpos)), "sigma_draft_ms": timeit(lambda: sig(z, cache, kv, bpos))}
for a_, net in pols.items():
    fn = policy_draft_fn(model, dc, st, net)
    res[a_] = {"params": sum(x.numel() for x in net.parameters()),
               "policy_ms": timeit(lambda: net(z.float().view(1, BLOCK, ED), c.float())),
               "draft_total_ms": timeit(lambda: fn(z, cache, kv, bpos, h=c))}
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[1], "w"), indent=1)
