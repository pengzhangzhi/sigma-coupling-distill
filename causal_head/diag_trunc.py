"""Diagnostic: real-loop AL (1 seed, 100 prompts) of the frozen cd5 drafter with plain top-K truncation (no head),
K in {full, 16, 64}, and per-slot mean acceptance prob sum_x min(p,q) at slot 0 in real rounds."""
import json, os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from scd.data import eval_prompts
from scd.sigma import DraftConsts, load_sigma
from scd.spec import make_draft_fn, _sample
from scd.student import load_student
from spec_head import spec_sample_q
torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma(); dc = DraftConsts(model); prompts = eval_prompts(tok, 100)
bb, _ = load_student(model, "data/cd5_tv_60k.pt")
base = make_draft_fn(model, dc, bb)
def trunc(K):
    def draft(z, cache, kv, bpos, anchor, gen):
        lg = base(z, cache, kv, bpos).float()[0]
        if K:
            v, i = lg.topk(K, -1)
            q = torch.zeros_like(lg).scatter_(1, i, v.softmax(-1))
        else:
            q = lg.softmax(-1)
        return _sample(q, gen), q
    return draft
res = {}
for name, K in [("full", 0), ("top16", 16), ("top64", 64)]:
    fn, tok_, rd = trunc(K), 0, 0
    for i, pr in enumerate(prompts):
        out, st = spec_sample_q(model, pr, fn, max_new=512, gen=torch.Generator(device="cuda").manual_seed(i))
        tok_ += out.numel(); rd += st["rounds"]
    res[name] = tok_ / rd
    print(name, round(res[name], 3), flush=True)
json.dump(res, open("results/trunc_seed0.json", "w"))
