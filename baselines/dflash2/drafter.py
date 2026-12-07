"""DFlash2 drafter in the shared loop interface (baselines/common/loop.py).

One round = the official dflash_generate drafting step: block [anchor, 32 x mask] -> 5-layer DFlash2 backbone (context
= Sigma features of committed positions < anchor) -> unary logits through Sigma's ar_head -> top-16 candidates per
slot -> candidate-selector chain sampled at T=1. Sampling uses causal_head.head.sample_chain (Gumbel-max over the
K x K transition scores) which draws d_j ~ softmax(score_j(. | d_{j-1})) exactly as the official
CandidateSelector.select (temperature 1: q = softmax(scores), multinomial), and returns that exact conditional q_j,
scattered to the vocabulary (0 outside the top-16) -> lossless. All randomness from `gen`.

Needs no Sigma features of the anchor (it only embeds the anchor token) -> native = True.
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from baselines.dflash2.model import IncrementalDrafter, build_draft  # noqa: E402
from causal_head.head import CandidateSelector as _CS, sample_chain  # noqa: E402


def load_draft(model, ckpt_path):
    ck = torch.load(ckpt_path, map_location="cuda", weights_only=True)
    d = build_draft(model.config, init=False)
    d.load_state_dict(ck["draft"])
    d = d.cuda().to(torch.bfloat16)
    d.candidate_selector.float()  # tiny; scores in fp32 (causal_head transitions run in fp32)
    return d.eval().requires_grad_(False), ck


class DFlash2Drafter:
    native = True

    def __init__(self, model, ckpt_path):
        self.d, _ = load_draft(model, ckpt_path)
        self.feat_layers = list(self.d.target_layer_ids)
        self.m = model
        self.inc = IncrementalDrafter(self.d, model)
        self.V = model.config.vocab_size

    def reset(self, ctx):
        self.inc.reset_state()

    @torch.no_grad()
    def draft(self, ctx, gen):
        hn = self.inc.hidden(ctx.ids, ctx.feats)  # [32,H]
        lg = self.d.compute_logits(hn, self.m.ar_head).float()  # unary logits [32,V]
        cs = self.d.candidate_selector
        unary, cand = torch.topk(lg, cs.top_k, dim=-1, sorted=False)
        scores = _CS.transitions(cs, hn, unary, cand, ctx.ids[0, -1])  # [32,K,K] (float)
        path, qk = sample_chain(scores, gen)
        d = cand.gather(1, path[:, None])[:, 0]
        q = torch.zeros(cand.shape[0], self.V, device=lg.device).scatter_(1, cand, qk)
        return d, q


def build(model, ckpt_path):
    return DFlash2Drafter(model, ckpt_path)
