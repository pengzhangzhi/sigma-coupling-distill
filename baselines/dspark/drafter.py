"""DSpark / DFlash drafter for the shared loops (baselines/common/loop.py interface).

Inference procedure = DeepSpec eval (deepspec/eval/dspark/{evaluator.py,draft_ops.py}) at bs=1, T=1:
  * block = [anchor ; mask x 31] at positions a .. a+31 (a = position of the last committed token), attending to the
    draft's own cache of projected target features of positions < a, plus the new ones since the last round
    (forward_dspark_draft_block; the cache is cropped back to the context after the block forward);
  * slot k predicts position a+1+k: 32 drafts, base logits = Sigma's AR head on the draft hidden;
  * DSpark: tokens sampled left to right, slot k's logits + Markov bias W2 W1[x_{k-1}] (x_{-1} = anchor), q_k =
    softmax(corrected logits) (sample_block_tokens); DFlash: q_k = softmax(base logits), all slots in parallel;
  * DSpark confidence head: the proposal is the longest prefix whose sigmoid(confidence) >= threshold
    (_confident_prefix_length). DeepSpec eval.py's default threshold is 0.0 = always the full block, which is our
    default too; `?thr=x` on the checkpoint path sets another one (tune only on held-out prompts 100:130).
The drafter only needs Sigma's features of positions < anchor, so it runs in both loops (native=True).

  build(model, "runs/bl-dspark-60k/step-60000.pt")          or ".../step-60000.pt?thr=0.5"
"""
import torch

from .sigma_draft import load_draft


def _sample(q, gen):
    return torch.multinomial(q, 1, generator=gen)[..., 0]


class DSparkDrafter:
    native = True

    def __init__(self, model, path, threshold=0.0):
        self.d, ck = load_draft(model, path)
        self.cfg, self.step = ck["cfg"], ck.get("step")
        self.feat_layers = list(self.cfg["target_layer_ids"])
        self.threshold = float(threshold)
        self.B = self.d.block_size
        self.past, self.L = None, 0

    def reset(self, ctx=None):
        self.past, self.L = None, 0

    @torch.no_grad()
    def draft(self, ctx, gen):
        d, B = self.d, self.B
        dev = ctx.ids.device
        a = ctx.ids.shape[1] - 1  # anchor position (last committed token); drafts for a+1 .. a+B
        if self.past is None or self.L > a:  # new sequence (or anything inconsistent): rebuild from scratch
            kvh, hd = d.cfg["num_key_value_heads"], d.cfg["head_dim"]
            e = torch.empty(1, kvh, 0, hd, device=dev, dtype=torch.bfloat16)
            self.past, self.L = [(e, e) for _ in d.layers], 0
        new_feats = ctx.feats[:, self.L:a]  # committed target features not yet in the draft cache
        ids = torch.full((1, B), d.mask_token_id, dtype=torch.long, device=dev)
        ids[:, 0] = ctx.ids[0, -1]
        pos = torch.arange(self.L, a + B, device=dev)[None]
        h, self.past = d.backbone(d.embed_tokens(ids), new_feats, pos, None, self.past)
        self.L = a
        base = d.lm_head(h)[0]  # [B, V] bf16, like the bf16 draft model in DeepSpec eval
        if d.markov_head is None:
            q = base.float().softmax(-1)
            toks = _sample(q, gen)
        else:
            toks, qs, prev = [], [], ids[:, 0]
            for k in range(B):
                lg = base[k:k + 1] + d.markov_head.bias(prev)
                qk = lg.float().softmax(-1)
                prev = _sample(qk, gen)
                toks.append(prev); qs.append(qk)
            toks, q = torch.cat(toks), torch.cat(qs)
        n = B
        if d.confidence_head is not None and self.threshold > 0:
            prev_ids = torch.cat([ids[:, :1], toks[None, :-1]], 1)
            below = d.confidence(h, prev_ids)[0].sigmoid() < self.threshold
            if bool(below.any()):
                # official returns an empty proposal when slot 0 is below threshold; our loops need n >= 1
                n = max(1, int(below.nonzero()[0, 0]))
        return toks[:n], q[:n]


def build(model, ckpt_path):
    path, _, opts = ckpt_path.partition("?")
    kw = dict(o.split("=") for o in opts.split("&") if o)
    return DSparkDrafter(model, path, threshold=float(kw.get("thr", 0.0)))
