"""Data: WildChat-writing prompts, Sigma chat template, token rows (ids, prompt_len), batching and anchor sampling.

A "row" is (ids LongTensor [T], prompt_len): prompt + reply tokens. Training uses on-policy rows (replies sampled from
Sigma's AR head at T=1, scripts/gen_onpolicy.py); the real-loop eval uses the first 100 held-out prompts.
"""
import json
import os

import torch

from .sigma import BLOCK

DATA_DIR = os.environ.get("SCD_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
HELDOUT_JSONL = os.path.join(DATA_DIR, "wildchat_writing_heldout.jsonl")
TRAIN_PROMPTS = os.path.join(DATA_DIR, "wildchat_writing_50k_prompts.jsonl")
MAX_LEN = 1024


def data_path(name):
    return name if os.path.isabs(name) or os.path.exists(name) else os.path.join(DATA_DIR, name)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_rows(paths):
    """Comma-separated .pt files of rows -> list of (ids, prompt_len)."""
    return [r for p in paths.split(",") for r in torch.load(data_path(p), weights_only=True)]


def prompt_text(row):
    """User turn of a WildChat-writing record ({"conversations": [{"value": user}, ...]} or {"prompt": user})."""
    return row["prompt"] if "prompt" in row else row["conversations"][0]["value"]


def chat_prompt_ids(tok, user):
    return tok(tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False)).input_ids


def tokenize_rows(tok, rows, max_len=MAX_LEN):
    """Records with a reference reply -> rows (prompt + reply + </s>). Used for the held-out set: the eval prompts are
    the prompts of the first 100 rows that survive this filter."""
    out = []
    for r in rows:
        user, reply = r["conversations"][0]["value"], r["conversations"][1]["value"]
        pid = chat_prompt_ids(tok, user)
        full = tok.apply_chat_template([{"role": "user", "content": user}, {"role": "assistant", "content": reply}], tokenize=False)
        fid = tok(full).input_ids + [tok.eos_token_id]
        if fid[: len(pid)] != pid or len(pid) >= max_len - 8:
            continue
        out.append((torch.tensor(fid[:max_len]), len(pid)))
    return out


def eval_prompts(tok, n=100):
    """The real-loop eval prompts: first n held-out prompts (token ids, on CUDA)."""
    return [ids[:plen].cuda() for ids, plen in tokenize_rows(tok, read_jsonl(HELDOUT_JSONL))[:n]]


def pad_batch(seqs, device="cuda"):
    T = max(s.numel() for s in seqs)
    ids = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : s.numel()] = s
    return ids.to(device)


def sample_anchors(rows, n, gen, need_full_block):
    """Per row up to n distinct block starts inside the reply (None if the reply is too short).
    need_full_block: anchor + 32 <= len, so every drafted slot has a target."""
    out = []
    for ids, plen in rows:
        hi = ids.numel() - (BLOCK if need_full_block else 1)
        if hi < plen:
            out.append(None)
            continue
        cand = torch.arange(plen, hi + 1)
        out.append(cand[torch.randperm(cand.numel(), generator=gen)[: min(n, cand.numel())]].sort().values)
    return out
