"""Gate 1: parity of the port with the official FlashMap code, imported from its repo paths.

  python baselines/flashmap/parity.py   (fp32, small config, CPU or GPU)

Official modules:
  training  /work/zp70/baseline_src/flashmap_specforge  specforge/modeling/draft/flashmap.py (FlashMapDraftModel)
            and specforge/algorithms/flashmap/model.py (OnlineFlashMapModel: flow + semigroup map objectives)
  inference /work/zp70/baseline_src/flashmap            flashmap/modeling_flashmap.py (release FlashMapDraftModel.draft)
The SpecForge package needs transformers 5.x (`transformers.initialization`) and pulls in sglang-side modules; we stub
only those imports (init functions -> torch.nn.init; flex backend / registry / DFlash-family helpers loaded from source)
and run the official classes unchanged with attention_backend="sdpa".
Checks: same weights + same inputs -> same DiT outputs, same stage-1 loss and gradients, same stage-2 loss and gradients
(teacher + two stop-grad student jumps + one graded jump), and release-code drafting (1 and 2 jumps from given noise)
== our drafter; plus our training-time boundary jump (0,1) == our inference draft for the same noise and anchor.
"""
import ast
import importlib
import os
import sys
import tempfile
import types

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
SF = "/work/zp70/baseline_src/flashmap_specforge"
FM = "/work/zp70/baseline_src/flashmap"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"


def _pkg(name, path=None):
    m = types.ModuleType(name)
    m.__path__ = [path] if path else []
    sys.modules[name] = m
    return m


def load_official():
    import transformers
    init = types.ModuleType("transformers.initialization")
    for f in ["kaiming_uniform_", "uniform_", "zeros_", "normal_", "ones_"]:
        setattr(init, f, getattr(torch.nn.init, f))
    sys.modules["transformers.initialization"] = init
    transformers.initialization = init
    _pkg("specforge", f"{SF}/specforge"); _pkg("specforge.modeling", f"{SF}/specforge/modeling")
    _pkg("specforge.modeling.draft", f"{SF}/specforge/modeling/draft")
    _pkg("specforge.algorithms", f"{SF}/specforge/algorithms")
    _pkg("specforge.algorithms.common", f"{SF}/specforge/algorithms/common")
    _pkg("specforge.algorithms.flashmap", f"{SF}/specforge/algorithms/flashmap")
    _pkg("specforge.core", f"{SF}/specforge/core")
    fab = types.ModuleType("specforge.modeling.draft.flex_attention_backend")
    fab.flex_attention_backend = lambda: None
    sys.modules[fab.__name__] = fab
    reg = types.ModuleType("specforge.modeling.draft.registry")
    reg.register_draft = lambda cls: cls
    sys.modules[reg.__name__] = reg
    # DFlash-family helpers: the official function sources, executed without the module's heavy imports
    src = open(f"{SF}/specforge/algorithms/common/dflash_family_model.py").read()
    keep = {"sample_anchor_positions", "build_block_labels", "slot_decay_weights"}
    tree = ast.parse(src)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    dff = types.ModuleType("specforge.algorithms.common.dflash_family_model")
    import typing
    dff.__dict__.update(torch=torch, nn=nn, Optional=typing.Optional, Tuple=typing.Tuple)
    exec(compile(tree, dff.__name__, "exec"), dff.__dict__)
    sys.modules[dff.__name__] = dff
    sfm = importlib.import_module("specforge.modeling.draft.flashmap")
    sfa = importlib.import_module("specforge.algorithms.flashmap.model")
    sys.path.insert(0, FM)
    rel = importlib.import_module("flashmap.modeling_flashmap")
    relc = importlib.import_module("flashmap.configuration_flashmap")
    return sfm, sfa, rel, relc


sfm, sfa, rel, relc = load_official()
from baselines.flashmap import model as M  # noqa: E402
from baselines.flashmap.drafter import FlashMapDrafter  # noqa: E402

V, TH, K = 512, 64, 4
cfg = M.default_config(target_hidden_size=TH, vocab_size=V, target_layer_ids=[0, 1], block_size=K, hidden_size=64,
                       num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, cond_dim=32, time_embed_dim=32)


def official_cfg(flow_map):
    c = {k: v for k, v in cfg.items() if k != "flow_map"}
    return sfm.FlashMapConfig(**c, flow_map=flow_map)


def randomize(m, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.08)
    return m


def maxdiff(a, b):
    return (a.double() - b.double()).abs().max().item()


report = {}
torch.manual_seed(0)
embed = nn.Embedding(V, TH).to(dev)
head = nn.Linear(TH, V, bias=False).to(dev)
for p in list(embed.parameters()) + list(head.parameters()):
    p.requires_grad_(False)
B, S, nA = 2, 24, 3
ids = torch.randint(0, V, (B, S), device=dev)
hs = torch.randn(B, S, 2 * TH, device=dev)
anchors = torch.tensor([[2, 9, 15], [4, 11, 19]], device=dev)
lens = torch.tensor([S, 21], device=dev)
_, tgt, emask = M.build_labels(ids, lens, anchors + 1, K)
pos = (anchors.unsqueeze(-1) + torch.arange(1, K + 1, device=dev)).flatten(1)
# official labels for the same anchors (loss mask = inside the row)
lm = (torch.arange(S, device=dev)[None] < lens[:, None]).float()
o_tgt, o_mask, _ = sfa.build_block_labels(ids, lm, anchors, torch.ones_like(anchors, dtype=torch.bool), K)
report["labels_equal"] = bool(torch.equal(o_tgt, tgt) and torch.equal(o_mask, emask))

# ---------- stage 1: model forward, loss, grads
mine = randomize(M.FlashMapDraftModel(cfg).to(dev), 1)
theirs = sfm.FlashMapDraftModel(official_cfg(False)).to(dev)
report["flow_state_dict_keys_equal"] = sorted(mine.state_dict()) == sorted(theirs.state_dict())
theirs.load_state_dict(mine.state_dict())
taus = torch.rand(B, nA, dtype=torch.float64, device=dev)
sched = M.DecodingErrorSchedule(V)
times = sched.t(taus)
noise = torch.randn(B, nA * K, V, device=dev)
report["schedule_equal"] = maxdiff(times, sfm.DecodingErrorSchedule(V).t(taus)) == 0.0

om = sfa.OnlineFlashMapModel(theirs, head, embed, stage="flow", attention_backend="sdpa", num_anchors=nA,
                             loss_decay_gamma=7.0, objective_chunk_blocks=2)
om.time_schedule.sample = lambda shape, device: (taus.float(), times)
om._noise = lambda shape, dtype, device: noise.clone().to(dtype)
mo = M.FlashMapObjective(mine, embed, head, stage="flow", gamma=7.0, chunk_blocks=2)
mo.sample_flow_times = lambda shape, device, gen: (taus.float(), times)
mo.noise = lambda shape, dtype, device, gen: noise.clone().to(dtype)
on, od, *_ = om._flow_forward(ids, hs, anchors, (o_tgt, o_mask, pos))
mn, md, _ = mo(ids, hs, anchors, tgt, emask)
(on / od).backward(); (mn / md).backward()
gd = max(maxdiff(p.grad, q.grad) for (n, p), (_, q) in zip(sorted(mine.named_parameters()), sorted(theirs.named_parameters())))
report["flow_loss"] = [(on / od).item(), (mn / md).item()]
report["flow_loss_absdiff"] = abs((on / od).item() - (mn / md).item())
report["flow_grad_maxabsdiff"] = gd

# ---------- stage 2: semigroup map distillation (frozen flow teacher), loss and grads
flow_mine = M.FlashMapDraftModel(cfg).to(dev); flow_mine.load_state_dict(mine.state_dict())
flow_theirs = sfm.FlashMapDraftModel(official_cfg(False)).to(dev); flow_theirs.load_state_dict(mine.state_dict())
map_mine = randomize(M.map_from_flow(flow_mine), 2)  # randomize so jump_embed / noise paths are live
map_theirs = sfm.FlashMapDraftModel(official_cfg(True)).to(dev)
report["map_state_dict_keys_equal"] = sorted(map_mine.state_dict()) == sorted(map_theirs.state_dict())
map_theirs.load_state_dict(map_mine.state_dict())
om2 = sfa.OnlineFlashMapModel(map_theirs, head, embed, stage="map", flow=flow_theirs, attention_backend="sdpa",
                              num_anchors=nA, loss_decay_gamma=7.0, objective_chunk_blocks=2)
mo2 = M.FlashMapObjective(map_mine, embed, head, stage="map", flow=flow_mine, gamma=7.0, chunk_blocks=2)
# draw the times with OUR sampler on a big batch first, to check the category split matches the official one
g = torch.Generator(device=dev).manual_seed(3)
kind_big = mo2.sample_map_times((8, 16), dev, g)[0]
torch.manual_seed(3)
kind_off = om2._sample_map_times((8, 16), dev)[0]
report["map_category_counts_mine_vs_official"] = [[int((kind_big == c).sum()) for c in range(3)],
                                                  [int((kind_off == c).sum()) for c in range(3)]]
kind = torch.tensor([[0, 1, 2], [2, 0, 1]], device=dev)  # every category present
s = torch.tensor([[0.3, 0.0, 0.2], [0.5, 0.7, 0.0]], device=dev, dtype=torch.float64)
u = torch.tensor([[0.3, 0.6, 0.5], [0.7, 0.7, 0.6]], device=dev, dtype=torch.float64)
t = torch.tensor([[0.3, 1.0, 0.8], [0.9, 0.7, 1.0]], device=dev, dtype=torch.float64)
om2._sample_map_times = lambda shape, device: (kind, s, u, t)
om2._noise = lambda shape, dtype, device: noise.clone().to(dtype)
mo2.noise = lambda shape, dtype, device, gen: noise.clone().to(dtype)
on, od, *_ = om2._map_forward(ids, hs, anchors, (o_tgt, o_mask, pos))
mn, md, _ = mo2(ids, hs, anchors, tgt, emask, times=(kind, s, u, t))
(on / od).backward(); (mn / md).backward()
gd = max(maxdiff(p.grad, q.grad) for (n, p), (_, q) in zip(sorted(map_mine.named_parameters()), sorted(map_theirs.named_parameters())))
report["map_loss"] = [(on / od).item(), (mn / md).item()]
report["map_loss_absdiff"] = abs((on / od).item() - (mn / md).item())
report["map_grad_maxabsdiff"] = gd

# ---------- inference: release FlashMapDraftModel.draft vs our drafter, given noise (1 and 2 jumps)
grids = {str(n): sched.jump_grid(n) for n in range(1, 5)}
rc = relc.FlashMapConfig(target_hidden_size=TH, vocab_size=V, target_layer_ids=[0, 1], block_size=K, hidden_size=64,
                         num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, cond_dim=32,
                         time_embed_dim=32, jump_grids=grids)
relm = rel.FlashMapDraftModel(rc).to(dev).float().eval()
sd = map_mine.state_dict()
missing, unexpected = relm.load_state_dict(sd, strict=False)
report["release_load_missing_unexpected"] = [list(missing), list(unexpected)]
fake = types.SimpleNamespace(encoder=types.SimpleNamespace(embed_tokens=embed), ar_head=head)
tmp = tempfile.NamedTemporaryFile(suffix=".pt", delete=False).name
torch.save({"model": sd, "config": map_mine.config, "step": 0}, tmp)
a_pos = 13
for n_steps in (1, 2):
    dr = FlashMapDrafter(fake, tmp + f"#steps={n_steps}")
    dr.m = dr.m.float(); dr.m.load_state_dict(sd)  # load_draft casts to bf16: restore exact fp32 weights
    dr.factor = dr.factor.float()
    dr._extend(hs[:1, :a_pos], 0)
    x0 = torch.randn(1, K, V, device=dev)
    mine_l = dr.draft_logits(ids[0, a_pos], a_pos, noise=x0)
    cache = rel.FlashMapCache(rc, 1, 64, device=dev, dtype=torch.float32)
    relm.extend_context(cache, hs[:1, :a_pos])
    rel_l = relm.draft(ids[0, a_pos].view(1), cache, embed, head, num_steps=n_steps, noise=x0)
    report[f"release_draft_{n_steps}step_maxabsdiff"] = maxdiff(mine_l, rel_l)
    report[f"release_draft_{n_steps}step_logit_scale"] = rel_l.abs().max().item()
    if n_steps == 1:
        # our training-time boundary jump delta_{0,1}(x0) for a block anchored at a_pos == our inference draft
        mo3 = M.FlashMapObjective(map_mine, embed, head, stage="map", flow=flow_mine)
        an = torch.tensor([[a_pos]], device=dev)
        ctx = mo3._block_context(map_mine, ids[:1], hs[:1], an)
        p1 = (an.unsqueeze(-1) + torch.arange(1, K + 1, device=dev)).flatten(1)
        with torch.no_grad():
            hid = mo3._evaluate(map_mine, x0, torch.zeros(1, K, device=dev), torch.ones(1, K, device=dev), ctx, p1)
        report["train_boundary_vs_inference_maxabsdiff"] = maxdiff(head(hid), mine_l)
        # the 1-step Cholesky noise path is the same distribution: compare the mean/cov of the noise read-out
        Ew = embed.weight
        zs = torch.randn(20000, TH, device=dev, dtype=torch.float64) @ dr.factor.double().T
        xs = torch.randn(20000, V, device=dev, dtype=torch.float64) @ Ew.double()
        report["cholesky_noise_cov_rel_err"] = (maxdiff(zs.T @ zs / 20000, xs.T @ xs / 20000) /
                                                (Ew.double().T @ Ew.double()).abs().max().item())
os.unlink(tmp)

# ---------- gradient coverage under bf16 autocast (our training precision; the official code uses bf16 params and no
# autocast): every trainable parameter must receive a gradient in both stages (regression test for the autocast
# weight-cast cache bug: casts made inside the no_grad semigroup target were reused by the graded evaluation).
if dev == "cuda":
    for stage in ("flow", "map"):
        net = randomize(M.FlashMapDraftModel(cfg).to(dev), 7) if stage == "flow" else randomize(M.map_from_flow(flow_mine), 8)
        ob = M.FlashMapObjective(net, embed, head, stage=stage, flow=flow_mine.to(torch.bfloat16) if stage == "map" else None,
                                 chunk_blocks=2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            n_, d_, _ = ob(ids, hs, anchors, tgt, emask, gen=torch.Generator(device=dev).manual_seed(0))
        (n_ / d_).backward()
        report[f"autocast_{stage}_params_without_grad"] = [k for k, q in net.named_parameters() if q.grad is None or q.grad.abs().sum() == 0]
        flow_mine = flow_mine.float()
ok = (report["labels_equal"] and report["flow_state_dict_keys_equal"] and report["map_state_dict_keys_equal"]
      and report["schedule_equal"] and report["flow_loss_absdiff"] < 1e-5 and report["flow_grad_maxabsdiff"] < 1e-5
      and report["map_loss_absdiff"] < 1e-5 and report["map_grad_maxabsdiff"] < 1e-5
      and report["release_draft_1step_maxabsdiff"] < 1e-4 and report["release_draft_2step_maxabsdiff"] < 1e-4
      and report["train_boundary_vs_inference_maxabsdiff"] < 1e-4
      and not report.get("autocast_flow_params_without_grad") and not report.get("autocast_map_params_without_grad"))
report["PASS"] = bool(ok)
import json  # noqa: E402
print(json.dumps(report, indent=1))
