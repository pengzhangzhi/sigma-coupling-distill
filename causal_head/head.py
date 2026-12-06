"""DFlash2-style causal candidate-selection head on top of the coupling-distilled drafter.

Architecture copied from z-lab DFlash2 (`CandidateSelector`, vendored in z-lab/dflash, dflash/model.py):
  candidates_j, unary_j = top-K of the backbone draft logits at slot j            (K = selector_top_k = 16)
  score_j(c | prev)     = unary_j[c] + < pred_emb(prev) * W h_j , succ_emb(c) >    (rank = selector_rank = 256)
  q_j(c | prev)         = softmax over the K candidates of score_j / T            (T = 1 here)
prev is the previous drafted token (slot 0: the last committed token, DFlash2's anchor_ids).
Init as DFlash2's Qwen3PreTrainedModel.post_init: every weight ~ N(0, 0.02), so the pair term starts ~0 and the head
starts as top-K truncation of the backbone.

Inference: the head is a first-order Markov chain over each slot's K candidates. We compute all K x K transition
scores of the block in one einsum, sample the chain with Gumbel-max (one noise row per slot), and return the drafted
tokens together with the exact conditional proposal q_j(.|d_{j-1}) (renormalised over the candidate set, scattered to
the vocabulary) for lossless speculative sampling.
"""
import torch
import torch.nn as nn

from scd.sigma import BLOCK, run_layers

K_DEFAULT, RANK_DEFAULT = 16, 256


class CandidateSelector(nn.Module):
    def __init__(self, vocab_size, hidden_size, rank=RANK_DEFAULT, top_k=K_DEFAULT, init_std=0.02):
        super().__init__()
        self.top_k = int(top_k)
        self.predecessor_codebook = nn.Embedding(vocab_size, rank)
        self.successor_codebook = nn.Embedding(vocab_size, rank)
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)
        for w in (self.predecessor_codebook.weight, self.successor_codebook.weight, self.hidden_projection.weight):
            nn.init.normal_(w, std=init_std)

    def candidates(self, logits):
        """logits [...,V] -> (unary [...,K], candidate ids [...,K]); DFlash2 uses torch.topk(sorted=False)."""
        return torch.topk(logits.float(), self.top_k, dim=-1, sorted=False)

    def pair_scores(self, hidden, unary, cand, pred):
        """Teacher-forced scores. hidden [B,N,H], unary/cand [B,N,K], pred [B,N] (predecessor token of each slot)."""
        hp = self.hidden_projection(hidden.float())
        return unary + torch.einsum("bnr,bnkr->bnk", self.predecessor_codebook(pred) * hp, self.successor_codebook(cand))

    def transitions(self, hidden, unary, cand, anchor):
        """One block: hidden [32,H], unary/cand [32,K], anchor token (0-d). -> scores [32,K(prev),K(next)].
        Row a of slot j>0 is the score given prev = cand[j-1,a]; slot 0 rows all use prev = anchor."""
        hp = self.hidden_projection(hidden.float())  # [32,R]
        prev = torch.cat([anchor.reshape(1, 1).expand(1, self.top_k), cand[:-1]], 0)  # [32,K]
        P = self.predecessor_codebook(prev) * hp[:, None]  # [32,K,R]
        return unary[:, None, :] + torch.einsum("jar,jbr->jab", P, self.successor_codebook(cand))

    # ---- DFlash2's own sequential selector, verbatim (temperature>0 branch), used only by the correctness checks
    def select_reference(self, hidden, logits, anchor_ids, temperature):
        unary, candidates = torch.topk(logits, self.top_k, dim=-1, sorted=False)
        hidden = self.hidden_projection(hidden)
        predecessor = anchor_ids
        path, q_rows = [], []
        for position in range(hidden.shape[1]):
            scores = unary[:, position] + torch.einsum(
                "br,bkr->bk",
                self.predecessor_codebook(predecessor) * hidden[:, position],
                self.successor_codebook(candidates[:, position]),
            )
            q = torch.softmax(scores.float() / temperature, dim=-1)
            index = torch.multinomial(q, 1)[:, 0]
            q_rows.append(q)
            predecessor = candidates[:, position].gather(-1, index[:, None])[:, 0]
            path.append(predecessor)
        return torch.stack(path, dim=1), candidates, torch.stack(q_rows, dim=1), unary


def sample_chain(scores, gen):
    """scores [32,K,K] -> (path index [32] (long, on device), q rows [32,K]) with path_j ~ softmax(scores[j, path_{j-1}])
    (path_{-1} = 0; slot 0 rows are identical). Gumbel-max: argmax over next for every possible prev in one op, then
    a 32-step pointer chase on the CPU (one small device->host copy)."""
    logq = scores.float().log_softmax(-1)
    u = torch.rand(scores.shape[0], scores.shape[2], device=scores.device, generator=gen).clamp_(1e-20, 1.0)
    g = -torch.log(-torch.log(u))
    nxt = (logq + g[:, None, :]).argmax(-1).cpu()  # [32,K]: chosen next index for each prev index
    path, a = [], 0
    for j in range(nxt.shape[0]):
        a = int(nxt[j, a])
        path.append(a)
    path_t = torch.tensor(path, device=scores.device)
    prev = torch.cat([path_t.new_zeros(1), path_t[:-1]])
    q = logq[torch.arange(scores.shape[0], device=scores.device), prev].exp()  # [32,K]
    return path_t, q


def make_head_draft_fn(model, dc, student, head, events=None):
    """draft(z, cache, key_valid, block_pos, anchor_tok, gen) -> (tokens [32], q [32,V] fp32 proposal over the vocab).
    events: optional list; per call appends a CUDA event recorded after the backbone logits (head timing)."""
    V = model.config.vocab_size

    def draft(z, cache, key_valid, block_pos, anchor_tok, gen):
        T = cache.seq_length()
        mask = torch.ones(1, 1, BLOCK, T + BLOCK, dtype=torch.bool, device=z.device)
        mask[:, :, :, :T] = key_valid[:, None, None, :]
        h, _ = run_layers(model, student.layers, dc.inputs(z), block_pos, mask, cache)
        hn = student.norm(h)
        lg = dc.logits(hn, z)[0]  # [32,V] fp32
        if events is not None:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            events.append(e)
        unary, cand = head.candidates(lg)
        path, qk = sample_chain(head.transitions(hn[0], unary, cand, anchor_tok), gen)
        d = cand.gather(1, path[:, None])[:, 0]
        q = torch.zeros(BLOCK, V, device=z.device).scatter_(1, cand, qk)
        return d, q
    return draft


def load_head(model, path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=True)
    cfg = ck["cfg"]
    head = CandidateSelector(model.config.vocab_size, model.config.hidden_size, cfg["rank"], cfg["top_k"]).to(device)
    head.load_state_dict(ck["ema"])
    return head.eval().requires_grad_(False), ck
