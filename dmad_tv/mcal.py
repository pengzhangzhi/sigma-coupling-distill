"""Draft-conditioned Monte-Carlo acceptance length (offline proxy for real-loop AL).

For each held-out block (context = gold prefix up to the anchor): draw one draft d ~ q(.|z) slot by slot (exactly as the
real loop samples a draft at T=1), run Sigma's AR head teacher-forced on [prefix, d] and accept slot i with probability
a_i = min(1, p_AR(d_i | prefix, d_<i) / q(d_i)). Lossless speculative sampling then emits
  E[tokens / round] = 1 + sum_k prod_{i<=k} a_i      (rejection -> 1 resampled token; all accepted -> bonus token)
so mc_al is an unbiased estimate of the real-loop tokens/round on these contexts. Unlike expected_al (student marginals
vs AR on the GOLD prefix), it scores the draft's joint coherence: slot i is judged given the drafter's own slots < i.

  python dmad_tv/mcal.py cd5=data/cd5_tv_60k.pt x=runs/.../add-2000.pt sigma
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scd.data import pad_batch, sample_anchors  # noqa: E402
from scd.sigma import BLOCK, ED, clean_pass, draft_logits  # noqa: E402


@torch.no_grad()
def mc_al(model, dc, rows, layers, norm, anchors_per_row=32, seed=1234, chunk=16, n_draws=1):
    """layers/norm: drafter (Sigma's own: model.encoder.layers, model.encoder.norm). Returns dict."""
    gen = torch.Generator().manual_seed(seed)
    anchors = sample_anchors(rows, anchors_per_row, gen, need_full_block=True)
    zgen = torch.Generator(device="cuda").manual_seed(seed + 1)  # same z_1 stream as scd.metrics.eval_offline
    sgen = torch.Generator(device="cuda").manual_seed(seed + 7)
    als, acc1 = [], []
    for (ids, _), an in zip(rows, anchors):
        if an is None:
            continue
        seq = ids[None].cuda()
        T = seq.shape[1]
        cache, _ = clean_pass(model, seq)
        for s in range(0, an.numel(), chunk):
            a_ = an[s:s + chunk].cuda()
            A = a_.numel()
            z = torch.randn(1, A * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zgen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lq = draft_logits(model, dc, layers, norm, z, a_[None], cache, T)[0]
            q = lq.float().softmax(-1)
            for _ in range(n_draws):
                d = torch.multinomial(q, 1, generator=sgen)[:, 0]  # [A*32]
                qd = q.gather(1, d[:, None])[:, 0]
                seqs = [torch.cat([ids[:a_[j].item()].cuda(), d[j * BLOCK:(j + 1) * BLOCK]]) for j in range(A)]
                b = pad_batch(seqs)
                _, h = clean_pass(model, b)
                pos = (a_[:, None] + torch.arange(BLOCK, device="cuda") - 1)  # hidden at x-1 predicts x
                hh = h.gather(1, pos[..., None].expand(-1, -1, h.shape[-1]))
                p = model.ar_head(hh).float().softmax(-1).view(A * BLOCK, -1)
                pd = p.gather(1, d[:, None])[:, 0]
                acc = (pd / qd.clamp(min=1e-30)).clamp(max=1).view(A, BLOCK)
                als.append(1 + torch.cumprod(acc, 1).sum(1))
                acc1.append(acc[:, 0])
                del p
    al = torch.cat(als)
    if os.environ.get("MCAL_DUMP"):
        torch.save(al.cpu(), os.environ["MCAL_DUMP"])
    # anchors are uniform over token positions, but real rounds start at positions with density ~ 1/AL (long rounds
    # skip ahead), so the real-loop tokens/round corresponds to the harmonic mean over positions
    return {"mc_al_hm": (1 / (1 / al).mean()).item(), "mc_al": al.mean().item(),
            "mc_al_se": (al.std() / al.numel() ** 0.5).item(),
            "mc_acc_slot1": torch.cat(acc1).mean().item(), "mc_n": al.numel()}


if __name__ == "__main__":
    from scd.data import load_rows
    from scd.sigma import DraftConsts, load_sigma
    from scd.student import load_student
    torch.backends.cuda.enable_cudnn_sdp(False)
    tok, model = load_sigma()
    dc = DraftConsts(model)
    rows = load_rows(os.environ.get("HELD", "onpolicy_heldout.pt"))
    for spec in sys.argv[1:]:
        if os.environ.get("MCAL_DIR"):
            os.environ["MCAL_DUMP"] = os.path.join(os.environ["MCAL_DIR"], spec.split("=")[0] + ".pt")
        if spec == "sigma":
            r = mc_al(model, dc, rows, model.encoder.layers, model.encoder.norm)
        else:
            name, path = spec.split("=", 1)
            st, _ = load_student(model, path)
            r = mc_al(model, dc, rows, st.layers, st.norm)
        print(spec, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
