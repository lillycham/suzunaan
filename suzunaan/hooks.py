"""Helpers for writing Backend.trace and Backend.ablated with PyTorch hooks.

Most of a trace is "call visit with this module's input or output". These helpers
handle the parts that repeat: removing hooks, numbering a block that runs more than
once (looped models), and attention weights for Llama/Qwen-style attention, which
fused kernels (SDPA, flash) never materialise.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F


@contextmanager
def hooks():
    """Collect hook handles; remove them all on the way out, even after an error.

        with hooks() as add:
            add(module.register_forward_hook(fn))
    """
    handles = []
    try:
        yield handles.append
    finally:
        for h in handles:
            h.remove()


class Counter:
    """Numbers the calls of a set of modules in the order they run, so that a module
    that runs twice (a looped block) is two layers. Reset at the start of each pass."""

    def __init__(self):
        self.n = 0

    def next(self):
        self.n += 1
        return self.n - 1


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def rope(x, cos, sin):
    """Rotary embedding as in Llama and Qwen: x (B, H, T, d), cos and sin (B, T, d)."""
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


def causal_mask(T, device, window=None):
    """(T, T) bool: True where query row may see key column (sliding window if given)."""
    pos = torch.arange(T, device=device)
    diff = pos[:, None] - pos[None, :]
    return (diff >= 0) & (diff < window) if window else diff >= 0


@torch.no_grad()
def qk_attention(module, h, cos, sin, window=None):
    """Attention weights (H, T, T) of a Llama/Qwen-style attention module on its input
    h (1, T, width), recomputed from its q_proj and k_proj (and q_norm and k_norm, when
    it has them), with rotary embeddings and grouped key/value heads.

    Recomputing is cheaper than asking the model for weights: Transformers only returns
    them from its slow "eager" attention, for every layer at once.
    """
    d = module.head_dim
    B, T, _ = h.shape
    q = module.q_proj(h).view(B, T, -1, d)
    k = module.k_proj(h).view(B, T, -1, d)
    if hasattr(module, "q_norm"):
        q, k = module.q_norm(q), module.k_norm(k)
    q, k = rope(q.transpose(1, 2), cos, sin), rope(k.transpose(1, 2), cos, sin)
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    scores = (q @ k.transpose(-2, -1)).float() / math.sqrt(d)
    scores = scores.masked_fill(~causal_mask(T, h.device, window), float("-inf"))
    return F.softmax(scores, dim=-1)[0]


@contextmanager
def zero_heads(o_projs, heads, head_dim, counter=None):
    """Switch off attention heads by zeroing their slice of the input of each layer's
    output projection.

    o_projs: the output projection modules, one per layer, in the order they run. With
    a counter (for a module that runs more than once), give each distinct module once:
    the layer is the counter's value at each call, so reset the counter before each
    forward pass.
    """
    by_layer = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)

    def make(index):
        def pre(module, args):
            layer = counter.next() if counter else index
            if layer not in by_layer:
                return None
            x = args[0].clone()
            for head in by_layer[layer]:
                x[..., head * head_dim:(head + 1) * head_dim] = 0
            return (x, *args[1:])
        return pre

    with hooks() as add:
        for i, m in enumerate(o_projs):
            add(m.register_forward_pre_hook(make(i)))
        yield
