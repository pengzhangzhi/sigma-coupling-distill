"""Gate 1: parity of the vendored port (model.py) with the ORIGINAL DeepSpec code imported from /work/zp70/DeepSpec
(upstream 005e03b), on a small random Qwen3 config with the same weights and inputs. Runs in the DeepSpec env
(transformers 5.10.2, torch 2.9.1) because DeepSpec does not import under the Sigma env's transformers 4.57:

  /work/zp70/deepspec_run/env/bin/python baselines/dspark/parity.py

Checks, for DSpark (markov 16 + confidence head) and DFlash (markov 0, no confidence head), fp32 and bf16:
  training forward (draft logits, confidence, eval mask, targets, aligned target logits), the loss (official
  compute_dspark_loss per row = per micro-batch, averaged = gradient accumulation) and every parameter gradient;
  inference: the official cached block forward (forward_dspark_draft_block, DynamicCache, sdpa) over several rounds
  of growing context vs our incremental backbone, plus the Markov-corrected step logits (sample_block_tokens);
  the LR schedule vs CosineAnnealingWarmupLR.
"""
import os
import sys

import torch
import torch.distributed as dist

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, "/work/zp70/DeepSpec")
from transformers import DynamicCache, Qwen3Config  # noqa: E402

import deepspec.modeling.dspark.qwen3.modeling as offm  # noqa: E402
from deepspec.eval.dspark.draft_ops import forward_dspark_draft_block  # noqa: E402
from deepspec.modeling.dspark.common import DSparkForwardOutput  # noqa: E402
from deepspec.modeling.dspark.loss import compute_dspark_loss  # noqa: E402
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel, build_draft_config  # noqa: E402
from deepspec.utils.optim import CosineAnnealingWarmupLR  # noqa: E402

from baselines.dspark.model import DSparkDraft, Rotary, cosine_warmup_lr, dspark_loss  # noqa: E402

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 1000))
dist.init_process_group("gloo", rank=0, world_size=1)
dev = "cuda"


class Args(dict):
    __getattr__ = dict.__getitem__
    __contains__ = dict.__contains__


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def maxabs(a, b):
    return (a.float() - b.float()).abs().max().item()


worst = {}
TAG = [""]


def report(name, a, b, tol):
    r = rel(a, b)
    ok = r <= tol
    worst[TAG[0] + name] = (r, ok)
    print(f"  {name:38s} rel {r:.2e} maxabs {maxabs(a, b):.2e} {'OK' if ok else 'FAIL'}", flush=True)


def run(variant, dtype):
    torch.manual_seed(0)
    V, H, T, B, A, BS = 512, 128, 96, 3, 4, 8
    tc = Qwen3Config(vocab_size=V, hidden_size=H, intermediate_size=256, num_hidden_layers=8, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=32, rms_norm_eps=1e-6, rope_theta=10000.0)
    if variant == "dspark":
        ma = dict(markov_rank=16, markov_head_type="vanilla", confidence_head_alpha=1.0, confidence_head_with_markov=True,
                  loss_decay_gamma=4.0, ce_loss_alpha=0.1, l1_loss_alpha=0.9)
    else:
        ma = dict(markov_rank=0, confidence_head_alpha=0.0, loss_decay_gamma=4.0, ce_loss_alpha=1.0, l1_loss_alpha=0.0)
    margs = Args(num_draft_layers=2, target_layer_ids=[1, 3, 5], block_size=BS, mask_token_id=V - 1, num_anchors=A, **ma)
    off = Qwen3DSparkModel(build_draft_config(tc, margs)).to(dev, dtype)
    cfg = dict(ma, num_draft_layers=2, hidden_size=H, intermediate_size=256, num_attention_heads=4,
               num_key_value_heads=2, head_dim=32, rms_norm_eps=1e-6, vocab_size=V, target_layer_ids=[1, 3, 5],
               block_size=BS, mask_token_id=V - 1)
    ours = DSparkDraft(cfg).to(dev, dtype)
    missing, unexpected = ours.load_state_dict({k: v for k, v in off.state_dict().items()
                                                if not k.startswith(("embed_tokens", "lm_head", "rotary_emb"))}, strict=True)
    ours.attach(off.embed_tokens, off.lm_head, Rotary(off.rotary_emb.inv_freq, off.rotary_emb.attention_scaling).to(dev))
    # random target states / tokens; reply = positions >= 20 of each row, rows of different length
    ids = torch.randint(0, V - 1, (B, T), device=dev)
    lens = torch.tensor([T, T - 10, T - 37], device=dev)
    pos = torch.arange(T, device=dev)[None]
    loss_mask = ((pos >= 20) & (pos < lens[:, None])).float()
    feats = torch.randn(B, T, 3 * H, device=dev, dtype=dtype)
    last = torch.randn(B, T, H, device=dev, dtype=dtype)
    anchors = torch.stack([torch.tensor([20, 33, 60, T - 3]), torch.tensor([25, 40, 70, 80]),
                           torch.tensor([19, 22, 41, 50])]).to(dev)  # incl. blocks running past the row end
    keep = torch.ones(B, A, dtype=torch.bool, device=dev)
    offm.sample_anchor_positions = lambda **kw: (anchors, keep)  # the official forward samples these with torch.rand
    print(f"== {variant} {dtype}", flush=True)
    TAG[0] = f"{variant}/{dtype}/"
    o = off(input_ids=ids, target_hidden_states=feats, loss_mask=loss_mask, target_last_hidden_states=last)
    m = ours(ids, feats, loss_mask, anchors, keep, last)
    tol = 2e-5 if dtype == torch.float32 else 2e-2
    report("draft_logits", m["draft_logits"], o.draft_logits, tol)
    report("aligned_target_logits", m["aligned_target_logits"], o.aligned_target_logits, tol)
    assert torch.equal(m["target_ids"], o.target_ids) and torch.equal(m["eval_mask"], o.eval_mask)
    print("  target_ids / eval_mask identical", flush=True)
    if o.confidence_pred is not None:
        report("confidence_pred", m["confidence_pred"], o.confidence_pred, tol)
    # loss: official per micro-batch (row) then / grad-accum steps; ours per_row mean
    lo = 0
    for b in range(B):
        ob = DSparkForwardOutput(**{k: (getattr(o, k)[b:b + 1] if getattr(o, k) is not None else None)
                                    for k in ["draft_logits", "target_ids", "eval_mask", "block_keep_mask",
                                              "confidence_pred", "aligned_target_logits"]})
        lo = lo + compute_dspark_loss(outputs=ob, loss_decay_gamma=margs.loss_decay_gamma, ce_loss_alpha=margs.ce_loss_alpha,
                                      l1_loss_alpha=margs.l1_loss_alpha, confidence_head_alpha=margs.confidence_head_alpha) / B
    lm, st = dspark_loss(m, cfg)
    report("loss", lm.detach(), lo.detach(), tol)
    print(f"    loss official {lo.item():.6f} ours {lm.item():.6f} | {st}", flush=True)
    lo.backward(); lm.backward()
    po = dict(off.named_parameters())
    gw = 0.0
    for n, p in ours.named_parameters():
        r = rel(p.grad, po[n].grad)
        gw = max(gw, r)
    print(f"  {'grads (worst param, rel)':38s} rel {gw:.2e} {'OK' if gw <= tol * 5 else 'FAIL'}", flush=True)
    worst[TAG[0] + "grads (worst param, rel)"] = (gw, gw <= tol * 5)

    # ---- inference: rounds of growing context, official DynamicCache path vs our incremental past
    off.config._attn_implementation = "sdpa"
    with torch.no_grad():
        seq = ids[:1]
        cache = DynamicCache()
        kvh, hd = 2, 32
        e = torch.empty(1, kvh, 0, hd, device=dev, dtype=dtype)
        past, L = [(e, e) for _ in ours.layers], 0
        posids = torch.arange(T + BS + 1, device=dev)[None]
        prev_start = 0
        for start in [30, 31, 36, 37, 45]:  # anchor positions (start); context = target feats of positions < start
            dids = torch.full((1, BS), V - 1, dtype=torch.long, device=dev)
            dids[:, 0] = seq[0, start]
            bh_o = forward_dspark_draft_block(off, draft_input_ids=dids, position_ids=posids, past_key_values_draft=cache,
                                              target_hidden_states=feats[:1, prev_start:start], start=start, block_size=BS)
            bh_m, past = ours.backbone(ours.embed_tokens(dids), feats[:1, L:start],
                                       torch.arange(L, start + BS, device=dev)[None], None, past)
            L = start
            prev_start = start
            report(f"infer block hidden @start={start}", bh_m, bh_o, tol)
            if off.markov_head is not None:
                base = off.compute_logits(bh_o)
                torch.manual_seed(start)
                toks, corr = off.sample_draft_tokens(base, first_prev_token_ids=dids[:, 0], temperature=1.0, hidden_states=bh_o)
                prev = torch.cat([dids[:, :1], toks[:, :-1]], 1)[0]
                mine = torch.stack([base[0, k] + ours.markov_head.bias(prev[k:k + 1])[0] for k in range(BS)])
                report(f"infer markov step logits @start={start}", mine, corr[0], tol)
                co = off.predict_confidence_step(bh_o, prev_token_ids=prev[None])
                cm = ours.confidence(bh_o, prev[None])
                report(f"infer confidence @start={start}", cm, co, tol)


for variant in ["dspark", "dflash"]:
    for dtype in [torch.float32, torch.bfloat16]:
        run(variant, dtype)

print("== LR schedule (CosineAnnealingWarmupLR, as stepped by BF16Optimizer)")
for total in [1000, 60000]:
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=6e-4)
    sch = CosineAnnealingWarmupLR(opt, total_steps=total, warmup_steps=int(0.04 * total))
    err = 0.0
    for s in range(total):
        err = max(err, abs(opt.param_groups[0]["lr"] - cosine_warmup_lr(s, 6e-4, total, 0.04)))
        opt.step(); sch.step()
    print(f"  total {total}: max |lr_official - lr_ours| = {err:.2e}")
    worst[f"lr schedule {total}"] = (err, err < 1e-5 * 6e-4)  # recursive-vs-closed-form cosine float noise
bad = [k for k, (r, ok) in worst.items() if not ok]
print("PARITY", "PASS" if not bad else f"FAIL {bad}")
