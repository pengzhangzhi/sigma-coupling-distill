"""The distilled drafter: a few copied Sigma layers + a copy of the final norm. Noise projection and diffusion head
stay frozen and shared with Sigma (see sigma.DraftConsts). Layer j is a copy of teacher layer l_j and reads Sigma's
clean KV cache at index l_j, so drafting needs no extra prefix encoding."""
import copy

import numpy as np
import torch
import torch.nn as nn

from .sigma import N_LAYERS


def evenly_spaced_layers(n, n_teacher=N_LAYERS):
    """n teacher layer indices, evenly spaced, first and last included: 5 -> [0, 6, 12, 19, 25]."""
    return [int(x) for x in np.round(np.linspace(0, n_teacher - 1, n))]


def student_from_teacher(model, layer_ids):
    st = nn.Module()
    st.layers = nn.ModuleList(copy.deepcopy(model.encoder.layers[i]) for i in layer_ids)
    st.norm = copy.deepcopy(model.encoder.norm)
    st.layer_ids = list(layer_ids)
    st.requires_grad_(True)
    for j, l in enumerate(layer_ids):
        assert st.layers[j].self_attn.layer_idx == l  # reads teacher layer l's KV cache
    return st


def load_student(model, path, device="cuda"):
    """Load a checkpoint written by scripts/train.py (EMA weights) as a bf16 inference drafter."""
    ck = torch.load(path, map_location=device, weights_only=True)
    st = student_from_teacher(model, ck["layers"]).to(device)
    st.load_state_dict(ck["ema"])
    return st.to(torch.bfloat16).eval().requires_grad_(False), ck
