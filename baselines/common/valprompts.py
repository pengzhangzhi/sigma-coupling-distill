"""Validation prompts for tuning / checkpoint choice (never the 100 test prompts): the first N prompts of the 50k
training pool that no drafter ever trained on (no on-policy row, or a reply too short for the trainers' >=48-token
filter) and that are not test prompts. Deterministic; cached to $SCD_RESULTS/baselines/val_prompts.pt."""
import os

import torch

from scd.data import HELDOUT_JSONL, TRAIN_PROMPTS, chat_prompt_ids, load_rows, prompt_text, read_jsonl, tokenize_rows


def val_prompts(tok, n=30):
    path = os.path.join(os.environ.get("SCD_RESULTS", "/work/zp70/sigma_cd/results"), "baselines", "val_prompts.pt")
    if not os.path.exists(path):
        used = {tuple(i[:p].tolist()) for i, p in load_rows("onpolicy_train_25k.pt,onpolicy_train_25k_b.pt") if i.numel() - p >= 48}
        test = {tuple(i[:p].tolist()) for i, p in tokenize_rows(tok, read_jsonl(HELDOUT_JSONL))}
        out = []
        for r in read_jsonl(TRAIN_PROMPTS):
            ids = chat_prompt_ids(tok, prompt_text(r))
            if tuple(ids) not in used and tuple(ids) not in test and len(ids) < 900:
                out.append(torch.tensor(ids))
            if len(out) == 100:
                break
        torch.save(out, path)
    return [x.cuda() for x in torch.load(path)[:n]]
