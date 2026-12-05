"""Generate on-policy training rows: T=1 samples from Sigma's AR head on WildChat-writing prompts (batched).

  python scripts/gen_onpolicy.py --start 0     --n 25000 --seed 0 --out data/onpolicy_train_25k.pt
  python scripts/gen_onpolicy.py --start 25000 --n 25000 --seed 2 --out data/onpolicy_train_25k_b.pt
  python scripts/gen_onpolicy.py --src data/wildchat_writing_heldout.jsonl --n 100 --seed 1 --out data/onpolicy_heldout.pt

Output: list of (ids LongTensor = prompt + sampled reply incl. </s>, prompt_len). ~2.4k tok/s on one H200.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scd.data import MAX_LEN, TRAIN_PROMPTS, chat_prompt_ids, prompt_text, read_jsonl  # noqa: E402
from scd.sigma import load_sigma, new_cache  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--src", default=TRAIN_PROMPTS)
p.add_argument("--out", required=True)
p.add_argument("--start", type=int, default=0)
p.add_argument("--n", type=int, default=25000)
p.add_argument("--bs", type=int, default=192)
p.add_argument("--max_new", type=int, default=512)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

tok, model = load_sigma()
eos = tok.eos_token_id
prompts = [torch.tensor(x) for x in (chat_prompt_ids(tok, prompt_text(r)) for r in read_jsonl(a.src)[a.start:a.start + a.n])
           if len(x) <= MAX_LEN - a.max_new]
order = sorted(range(len(prompts)), key=lambda i: prompts[i].numel())  # length-sorted batches
gen = torch.Generator(device="cuda").manual_seed(a.seed)
out, t0, ntok = [None] * len(prompts), time.time(), 0
for b0 in range(0, len(order), a.bs):
    idx = order[b0:b0 + a.bs]
    ps = [prompts[i] for i in idx]
    B, P = len(ps), max(x.numel() for x in ps)
    ids = torch.zeros(B, P, dtype=torch.long)
    kv = torch.zeros(B, P, dtype=torch.bool)  # left padding, masked out of attention
    for j, x in enumerate(ps):
        ids[j, P - x.numel():] = x
        kv[j, P - x.numel():] = True
    ids, kv = ids.cuda(), kv.cuda()
    pos = (kv.long().cumsum(1) - 1).clamp_min(0)
    cache = new_cache(model)
    with torch.no_grad():
        h = model._encode_clean(ids, 0, pos, kv, cache)
        last = pos[:, -1]
        toks, done = [], torch.zeros(B, dtype=torch.bool, device="cuda")
        for t in range(a.max_new):
            nt = torch.multinomial(model.ar_head(h[:, -1]).float().softmax(-1), 1, generator=gen)[:, 0]
            nt = torch.where(done, torch.full_like(nt, eos), nt)
            toks.append(nt)
            done |= nt == eos
            if done.all():
                break
            kv = torch.cat([kv, torch.ones(B, 1, dtype=torch.bool, device="cuda")], 1)
            last = last + 1
            h = model._encode_clean(nt[:, None], P + t, last[:, None], kv, cache)
    g = torch.stack(toks, 1).cpu()
    for j, i in enumerate(idx):
        r = g[j]
        e = (r == eos).nonzero()
        r = r[: e[0, 0] + 1] if len(e) else r
        out[i] = (torch.cat([prompts[i], r]), prompts[i].numel())
        ntok += r.numel()
    print(f"{b0 + B}/{len(order)} rows, {ntok} tokens, {ntok / (time.time() - t0):.0f} tok/s", flush=True)
torch.save(out, a.out)
print("saved", a.out, len(out))
