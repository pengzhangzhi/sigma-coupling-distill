"""Where does the noise-optimization gain come from? For the final optimized z of each run, recompute per-block TV to
the optimized target with the logits split into backbone(z) + prior(z) = (alpha/s2) z E^T, swapping either part back to
its z_0 value. python noise_opt/decompose.py <results dir>"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scd.data import load_rows
from scd.distill import slot_weights
from scd.metrics import expected_al
from scd.sigma import BLOCK, ED, DraftConsts, clean_pass, run_layers, packed_positions, packed_mask, load_sigma
from scd.student import load_student
torch.backends.cuda.enable_cudnn_sdp(False)
D = sys.argv[1]
tok, model = load_sigma(); dc = DraftConsts(model)
st, _ = load_student(model, os.path.join(os.environ.get("SCD_DATA", "data"), "cd5_tv_60k.pt"))
rows = load_rows("onpolicy_heldout.pt"); W = slot_weights(7.0)
g = dc.gamma.reshape(()); coef = (torch.sigmoid(-g).sqrt() / torch.sigmoid(g)).float()


@torch.no_grad()
def parts(z, an, cache, T, layers, norm):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h, _ = run_layers(model, layers, dc.inputs(z), packed_positions(an), packed_mask(an, T), cache)
    with torch.autocast("cuda", enabled=False):
        bb = model.diffusion_head(norm(h).to(torch.bfloat16)).float()
        pr = (coef * z.float()) @ dc.E.t()
    return bb[0], pr[0]


for f in sorted(x for x in os.listdir(D) if x.endswith(".pt") and "_lr" in x):
    r = torch.load(os.path.join(D, f), weights_only=False)
    tgt = r["args"]["target"]; last = max(k for k in r["z"])
    meta, Z0, ZN = r["meta"], r["meta"]["z0"], r["z"][last]
    acc = {k: [] for k in ("z0", "full", "backbone_only", "prior_only")}
    i = 0
    for row in meta["row"].unique(sorted=False).tolist():
        idx = (meta["row"] == row).nonzero()[:, 0]
        ids, _ = rows[row]; seq = ids[None].cuda(); T = seq.shape[1]
        an = meta["anchor"][idx].cuda()[None]; A = an.shape[1]
        z0 = Z0[idx].cuda().double().view(1, -1, ED); zn = ZN[idx].cuda().double().view(1, -1, ED)
        with torch.no_grad():
            cache, hfin = clean_pass(model, seq)
            if tgt == "teacher":
                b, p_ = parts(z0, an, cache, T, model.encoder.layers, model.encoder.norm); P = (b + p_).softmax(-1)
            else:
                ti = (an[0, :, None] + torch.arange(BLOCK, device="cuda") - 1).reshape(-1)
                P = model.ar_head(hfin[0, ti]).float().softmax(-1)
            b0, p0 = parts(z0, an, cache, T, st.layers, st.norm); bn, pn = parts(zn, an, cache, T, st.layers, st.norm)
            for k, lg in (("z0", b0 + p0), ("full", bn + pn), ("backbone_only", bn + p0), ("prior_only", b0 + pn)):
                tv = 0.5 * (lg.softmax(-1) - P).abs().sum(-1).view(A, BLOCK)
                acc[k].append(((tv * W).sum(-1) / W.sum()).cpu())
    out = {k: torch.cat(v).mean().item() for k, v in acc.items()}
    red = out["z0"] - out["full"]
    print(f"{f:18s} target={tgt:7s} weighted TV: z0 {out['z0']:.3f} full {out['full']:.3f} | only backbone moved "
          f"{out['backbone_only']:.3f} | only prior moved {out['prior_only']:.3f} | share of reduction: backbone "
          f"{(out['z0'] - out['backbone_only']) / red:.0%}, prior {(out['z0'] - out['prior_only']) / red:.0%}", flush=True)
