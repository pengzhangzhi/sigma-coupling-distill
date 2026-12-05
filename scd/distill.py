"""Coupling distillation loss.

For the same prefix and the same noise z, the student's draft q_s(.|z) is trained to match Sigma's draft q_t(.|z)
slot by slot in total variation. Matching the z-conditioned drafts (not just the marginals) keeps the student coupled
to the teacher's noise, which is what lets its samples be accepted as often as the teacher's.
Slot k of the 32-token block is weighted by exp(-k / gamma): early slots matter most for acceptance length.
"""
import torch

from .sigma import BLOCK, clean_pass, draft_logits


def slot_weights(gamma, device="cuda"):
    return torch.exp(-torch.arange(BLOCK, device=device, dtype=torch.float32) / gamma)


def coupling_tv_loss(model, dc, student, ids, anchors, z, weights):
    """ids [B,T] right-padded rows, anchors [B,A] block starts, z [B,A*32,ED] float64.
    Returns (weighted TV loss, detached stats [loss, mean TV, TV slots 1-4, top-1 agreement])."""
    B, T = ids.shape
    A = anchors.shape[1]
    with torch.no_grad():
        cache, _ = clean_pass(model, ids)
        lt = draft_logits(model, dc, model.encoder.layers, model.encoder.norm, z, anchors, cache, T)
        pt = lt.softmax(-1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ls = draft_logits(model, dc, student.layers, student.norm, z, anchors, cache, T)
    tv = 0.5 * (ls.softmax(-1) - pt).abs().sum(-1).view(B, A, BLOCK)
    loss = (tv * weights).sum(-1).mean() / weights.sum()
    with torch.no_grad():
        top1 = (ls.argmax(-1) == lt.argmax(-1)).float().mean()
        stats = torch.stack([loss.detach(), tv.mean(), tv[..., :4].mean(), top1])
    return loss, stats
