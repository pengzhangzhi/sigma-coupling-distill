"""Glue between DSparkDraft (model.py) and Sigma: config, construction, checkpoint I/O."""
import torch

from .model import DFLASH_DEFAULTS, DSPARK_DEFAULTS, DSparkDraft, Rotary

# Sigma (26 layers): DeepSpec/z-lab rule for 5 draft layers, round(1 + i*(L-4)/4) -> [1, 6, 12, 18, 23]
# (gives the official [1,9,17,25,33] for 36-layer Qwen3-4B/8B and [1,10,19,28,37] for 40-layer Qwen3-14B).
TARGET_LAYERS = [1, 6, 12, 18, 23]
MASK_TOKEN_ID = 16  # <SPECIAL_16>: reserved, untrained, never occurs in the 50k training rows (official: unused id 151669)
BLOCK = 32


def target_layer_ids(n_target, n_draft=5):
    s, e = 1, n_target - 3
    return [round(s + i * (e - s) / (n_draft - 1)) for i in range(n_draft)]


assert target_layer_ids(26) == TARGET_LAYERS and target_layer_ids(36) == [1, 9, 17, 25, 33]


def make_cfg(model, variant):
    sc = model.config
    base = {"dspark": DSPARK_DEFAULTS, "dflash": DFLASH_DEFAULTS}[variant]
    return dict(base, variant=variant, hidden_size=sc.hidden_size, intermediate_size=sc.intermediate_size,
                num_attention_heads=sc.num_attention_heads, num_key_value_heads=sc.num_key_value_heads,
                head_dim=sc.head_dim, rms_norm_eps=sc.rms_norm_eps, vocab_size=sc.vocab_size, initializer_range=0.02,
                target_layer_ids=TARGET_LAYERS, block_size=BLOCK, mask_token_id=MASK_TOKEN_ID)


def build_draft(model, cfg, dtype=torch.bfloat16):
    """Fresh (official init) or to-be-loaded draft on Sigma: frozen Sigma embed_tokens / ar_head / RoPE attached."""
    d = DSparkDraft(cfg).cuda().to(dtype)
    rot = model.encoder.rotary_emb
    return d.attach(model.encoder.embed_tokens, model.ar_head, Rotary(rot.inv_freq, rot.attention_scaling).cuda())


def load_draft(model, path):
    ck = torch.load(path, map_location="cuda", weights_only=True)
    d = build_draft(model, ck["cfg"])
    d.load_state_dict(ck["draft"])
    return d.eval().requires_grad_(False), ck
