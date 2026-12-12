"""What does a trained (sample-mode) critic detect? Scores held-out blocks of different kinds with the critic of a gan2
run and reports mean logits and the fraction called "real" for both heads, at the run's noise distribution and at a few
fixed noise levels.
  python dmad_tv/d_probe.py --run_from <run dir>   (run must be --input sample)
"""
import json
import os
import sys

import torch

run_from = sys.argv[sys.argv.index("--run_from") + 1]
cfg = json.load(open(os.path.join(run_from, "cfg.json")))
sys.argv = [sys.argv[0], "--run", "probe", "--runs_dir", os.environ.get("TMPDIR", "/tmp") + "/dprobe",
            "--input", "sample", "--noise_tmax", cfg["noise_tmax"], "--sn", cfg["sn"]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_gan2 as g  # noqa: E402

m = g.m
ck = torch.load(os.path.join(run_from, "latest.pt"), map_location="cuda", weights_only=False)
g.disc.load_state_dict(ck["disc"]); m.student.load_state_dict(ck["ema"])
g.disc.eval()
E = m.E
rows = m.held_rows[:60]
gen = torch.Generator().manual_seed(11)
anchors = m.sample_anchors(rows, 16, gen, need_full_block=True)
torch.manual_seed(0)
res = {}


def add(k, t_, r_):
    res.setdefault(k, ([], []))
    res[k][0].append(t_.reshape(-1)); res[k][1].append(r_.reshape(-1))


with torch.no_grad():
    for t_fixed in [None, 0.05, 0.25, 0.45]:
        res = {}
        other = None
        for (ids, plen), an in zip(rows, anchors):
            if an is None:
                continue
            seq = ids[None].cuda()
            T = seq.shape[1]
            A = an.numel()
            an_ = an[None].cuda()
            lens = torch.tensor([ids.numel()], device="cuda")
            cache, hfin = m.clean_pass(m.model, seq)
            pos = m.packed_positions(an_)
            valid = torch.ones(1, A, m.BLOCK, dtype=torch.bool, device="cuda")
            pb = {"anchors": an_, "T": T, "cache": cache, "valid": valid}
            z = torch.randn(1, A * m.BLOCK, m.ED, device="cuda", dtype=torch.float64)
            gold = seq.gather(1, pos)
            ps = m.student_logits(z, an_, cache, T)[0].float().softmax(-1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pt = m.draft_logits(m.model, m.dc, m.model.encoder.layers, m.model.encoder.norm, z, an_, cache, T)[0].float().softmax(-1)
            par = m.model.ar_head(hfin[0, (pos[0] - 1)]).float().softmax(-1)
            kinds = {
                "AR gold (positive)": gold[0],
                "AR gold, shuffled within block": gold[0].view(A, -1)[:, torch.randperm(m.BLOCK, device="cuda")].reshape(-1),
                "AR marginal samples (teacher-forced p_AR)": torch.multinomial(par, 1)[:, 0],
                "teacher samples q_T(.|z)": torch.multinomial(pt, 1)[:, 0],
                "teacher argmax": pt.argmax(-1),
                "student samples q_S(.|z)": torch.multinomial(ps, 1)[:, 0],
                "student argmax": ps.argmax(-1),
            }
            if other is not None and other.numel() >= gold.numel():
                kinds["AR gold of ANOTHER row (wrong context)"] = other[:gold.numel()]
            other = torch.cat([seq[0, plen:], seq[0, plen:]])[: 16 * m.BLOCK * 2]
            t = g.sample_t(1, A) if t_fixed is None else torch.full((1, A), t_fixed, device="cuda")
            for k, tok in kinds.items():
                if tok.numel() != A * m.BLOCK:
                    continue
                H = E[tok].view(1, -1, m.ED)
                tt, rr = g.disc(g.feats(H, pb, t), valid)
                add(k, tt, rr)
        print(f"\n== noise: {'training distribution' if t_fixed is None else f't = {t_fixed}'}  "
              f"(teacher head / AR head: mean logit, % called real)")
        for k, (tt, rr) in res.items():
            tt, rr = torch.cat(tt), torch.cat(rr)
            print(f"  {k:45s} T {tt.mean():+6.2f} {100 * (tt > 0).float().mean():5.1f}% | R {rr.mean():+6.2f} "
                  f"{100 * (rr > 0).float().mean():5.1f}%")
