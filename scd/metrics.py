"""Offline (teacher-forced) drafter metrics on held-out rows: T=1 expected acceptance length, TV to the AR target,
teacher-student TV and top-1 agreement. All drafters see identical anchors and noise z."""
import torch

from .data import sample_anchors
from .sigma import BLOCK, ED, clean_pass, draft_logits


def tv_chunked(lq, lp, chunk=4096):
    """TV(softmax(lq), softmax(lp)) per row; lq, lp [N,V] logits -> [N]."""
    return torch.cat([0.5 * (lq[i:i + chunk].float().softmax(-1) - lp[i:i + chunk].float().softmax(-1)).abs().sum(-1)
                      for i in range(0, lq.shape[0], chunk)])


def expected_al(tv):
    """tv [N,32] (per-slot TV to the target) -> expected tokens per round at T=1, bonus token included:
    1 + sum_k prod_{i<=k} (1 - tv_i)."""
    return 1 + torch.cumprod(1 - tv, dim=1).sum(1)


@torch.no_grad()
def eval_offline(model, dc, rows, anchors_per_row, drafters, seed=0, max_anchor_batch=16):
    """drafters: {name: None (Sigma's own 26-layer drafter) | student module}. Returns {f"{name}/{metric}": value}."""
    gen = torch.Generator().manual_seed(seed)
    anchors = sample_anchors(rows, anchors_per_row, gen, need_full_block=True)
    zgen = torch.Generator(device="cuda").manual_seed(seed + 1)
    acc = {n: {k: [] for k in ["al", "tv_tgt", "tv_teacher", "top1_teacher"]} for n in drafters}
    teacher = (model.encoder.layers, model.encoder.norm)
    for (ids, _), an in zip(rows, anchors):
        if an is None:
            continue
        seq = ids[None].cuda()
        T = seq.shape[1]
        cache, hfin = clean_pass(model, seq)
        for s in range(0, an.numel(), max_anchor_batch):
            a = an[s:s + max_anchor_batch][None].cuda()
            A = a.shape[1]
            z = torch.randn(1, A * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zgen)
            tgt_idx = (a[0, :, None] + torch.arange(BLOCK, device="cuda") - 1).reshape(-1)
            lp = model.ar_head(hfin[0, tgt_idx]).float()  # AR target for position x comes from the hidden at x-1
            outs, lt = {}, None
            for n, st in drafters.items():
                layers, norm = teacher if st is None else (st.layers, st.norm)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    outs[n] = draft_logits(model, dc, layers, norm, z, a, cache, T)[0]
                if st is None:
                    lt = outs[n]
            if lt is None:
                lt = draft_logits(model, dc, *teacher, z, a, cache, T)[0]
            for n, lq in outs.items():
                tv = tv_chunked(lq, lp).view(A, BLOCK)
                acc[n]["al"].append(expected_al(tv))
                acc[n]["tv_tgt"].append(tv)
                acc[n]["tv_teacher"].append(tv_chunked(lq, lt).view(A, BLOCK))
                acc[n]["top1_teacher"].append((lq.argmax(-1) == lt.argmax(-1)).float().view(A, BLOCK))
    res = {}
    for n, d in acc.items():
        al = torch.cat(d["al"])
        res[f"{n}/expected_al"] = al.mean().item()
        res[f"{n}/n_blocks"] = al.numel()
        res[f"{n}/tv_target"] = torch.cat(d["tv_tgt"]).mean().item()
        res[f"{n}/tv_teacher"] = torch.cat(d["tv_teacher"]).mean().item()
        res[f"{n}/top1_agree_teacher"] = torch.cat(d["top1_teacher"]).mean().item()
        res[f"{n}/tv_target_by_pos"] = torch.cat(d["tv_tgt"]).mean(0).tolist()
    return res
